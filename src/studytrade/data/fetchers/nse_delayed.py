"""
StudyTrade — Official NSE India Website Option Chain Delayed Feed
==================================================================

Fetches official delayed option chain snapshots directly from nseindia.com (via Option Chain v3).
Extracts top-of-book bid, ask, last traded price (LTP), implied volatility (IV),
and open interest (OI) for NIFTY and BANKNIFTY contracts.

Streams live/delayed quotes directly into:
1. `LiveTickCache` for sub-second in-memory matching.
2. `paper_open_positions` in `paper_journal.db` for mark-to-market PnL and auto-square-off evaluation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Any

from curl_cffi import requests

from studytrade.live.session_engine import get_live_tick_cache
from studytrade.paper.journal import PaperJournal

logger = logging.getLogger("studytrade.nse_delayed")
IST = timezone(timedelta(hours=5, minutes=30))


def _is_nse_market_open_ist() -> bool:
    """Return True if NSE F&O market is currently in live session (Mon-Fri 09:15-15:35 IST)."""
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False
    t = now.time()
    return dtime(9, 10) <= t <= dtime(15, 35)


class NSEOptionChainFetcher:
    """
    Scrapes official NSE India Option Chain (Option Chain v3) with browser impersonation
    and populates LiveTickCache & PaperJournal.
    """

    BASE_URL = "https://www.nseindia.com"
    CHAIN_PAGE = "https://www.nseindia.com/option-chain"
    CONTRACT_INFO_API = "https://www.nseindia.com/api/option-chain-contract-info?symbol={symbol}"
    CHAIN_V3_API = "https://www.nseindia.com/api/option-chain-v3?type={chain_type}&symbol={symbol}&expiry={expiry}"
    INDEX_SYMBOLS = frozenset({"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"})

    @classmethod
    def chain_type(cls, symbol: str) -> str:
        """NSE distinguishes index ('Indices') and stock ('Equity') option chains."""
        return "Indices" if symbol.upper() in cls.INDEX_SYMBOLS else "Equity"

    def __init__(self, cache_ttl_seconds: int = 10) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        self._off_hours_ttl_seconds = 900
        self._lock = threading.Lock()
        self._session: requests.Session | None = None
        self._last_fetch_time: dict[str, float] = {}
        self._cached_results: dict[str, dict[str, Any]] = {}
        self._expiry_cache: dict[str, tuple[float, list[str]]] = {}
        self._last_sync_stats: dict[str, Any] = {
            "last_synced": None,
            "ticks_updated": 0,
            "status": "IDLE",
        }

    def _get_session(self) -> requests.Session:
        with self._lock:
            if self._session is None:
                self._session = requests.Session(impersonate="chrome120")
                self._session.headers.update({
                    "Referer": self.CHAIN_PAGE,
                    "Accept-Language": "en-US,en;q=0.9",
                    "Accept": "application/json, text/plain, */*",
                })
                # Warm up session with option chain page to establish Akamai cookies
                try:
                    self._session.get(self.CHAIN_PAGE, timeout=5)
                except Exception as e:
                    logger.warning(f"Failed to initialize NSE session cookies: {e}")
            return self._session

    @staticmethod
    def format_contract_symbol(underlying: str, expiry_str: str, strike: float, opt_type: str) -> str:
        """
        Formats contract symbol matching StudyTrade convention:
        e.g. 'NIFTY26NOV25950CE'
        """
        dt = None
        for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(expiry_str, fmt)
                break
            except ValueError:
                pass
        if dt is None:
            dt = datetime.now()

        strike_int = int(strike) if strike == int(strike) else strike
        mon = dt.strftime("%b").upper()
        day = dt.strftime("%d")
        return f"{underlying.upper()}{day}{mon}{strike_int}{opt_type.upper()}"

    def get_expiry_dates(self, symbol: str = "NIFTY") -> list[str]:
        """Return all available NSE expiry date strings (DD-Mon-YYYY) for symbol."""
        now = time.time()
        cached = self._expiry_cache.get(symbol)
        eff_ttl = 300 if _is_nse_market_open_ist() else self._off_hours_ttl_seconds
        if cached and (now - cached[0]) < eff_ttl and cached[1]:
            return list(cached[1])

        info_url = self.CONTRACT_INFO_API.format(symbol=symbol)
        sess = self._get_session()
        exp_dates: list[str] = []
        for attempt in range(2):
            r_info = sess.get(info_url, timeout=5)
            if r_info.status_code == 200:
                exp_dates = list(r_info.json().get("expiryDates", []))
                break
            if attempt == 0 and r_info.status_code in (401, 403, 404):
                with self._lock:
                    self._session = None
                sess = self._get_session()
            else:
                break

        if exp_dates:
            self._expiry_cache[symbol] = (now, exp_dates)
        return exp_dates

    def get_month_expiries(self, symbol: str = "NIFTY") -> list[str]:
        """Return all weekly and monthly expiry dates in the current month (or next available)."""
        exp_dates = self.get_expiry_dates(symbol)
        if not exp_dates:
            return []
        today = datetime.now(IST).date()
        month_exps: list[str] = []
        for exp_str in exp_dates:
            for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(exp_str, fmt).date()
                    if dt.year == today.year and dt.month == today.month and dt >= today:
                        month_exps.append(exp_str)
                    break
                except ValueError:
                    continue
        return month_exps if month_exps else [exp_dates[0]]

    def get_cached_chain(self, symbol: str, expiry: str | None = None) -> dict[str, Any] | None:
        """Return cached NSE option chain without making a network request."""
        if expiry:
            return self._cached_results.get(f"{symbol}|{expiry}")
        for key, val in self._cached_results.items():
            if key.startswith(f"{symbol}|") and val:
                return val
        return None

    def fetch_multi_expiry_chains(
        self, symbol: str = "NIFTY", expiries: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Fetch option chains for all current-month weekly & monthly expiries in parallel."""
        target_expiries = expiries or self.get_month_expiries(symbol)
        if not target_expiries:
            return []
        chains: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(5, len(target_expiries))) as pool:
            futs = [pool.submit(self.fetch_index_chain, symbol, exp) for exp in target_expiries]
            for fut in futs:
                try:
                    res = fut.result()
                    if res:
                        chains.append(res)
                except Exception as exc:
                    logger.warning("Multi-expiry fetch error for %s: %s", symbol, exc)
        return chains

    def fetch_index_chain(self, symbol: str = "NIFTY", expiry: str | None = None) -> dict[str, Any] | None:
        """
        Fetch option chain snapshot for an index from NSE website.
        Uses tight TTL during live NSE hours and longer TTL after hours so
        MCX/portal syncs remain sub-second.
        """
        now = time.time()
        cache_key = f"{symbol}|{expiry or ''}"
        eff_ttl = self.cache_ttl_seconds if _is_nse_market_open_ist() else self._off_hours_ttl_seconds
        if cache_key in self._last_fetch_time and (now - self._last_fetch_time[cache_key]) < eff_ttl:
            return self._cached_results.get(cache_key)

        sess = self._get_session()
        try:
            target_expiry = expiry
            if not target_expiry:
                exp_dates = self.get_expiry_dates(symbol)
                if exp_dates:
                    target_expiry = exp_dates[0]

            if not target_expiry:
                logger.warning(f"No expiry date resolved for {symbol}")
                self._last_fetch_time[cache_key] = now
                return self._cached_results.get(cache_key)

            # Fetch Option Chain v3
            chain_url = self.CHAIN_V3_API.format(
                chain_type=self.chain_type(symbol), symbol=symbol, expiry=target_expiry
            )
            r_chain = sess.get(chain_url, timeout=6)
            if r_chain.status_code != 200:
                logger.warning(f"NSE chain API returned status {r_chain.status_code} for {symbol}")
                self._last_fetch_time[cache_key] = now
                return self._cached_results.get(cache_key)

            raw_data = r_chain.json()
            records = raw_data.get("records", {})
            spot_price = float(records.get("underlyingValue") or 0.0)
            exp_iso = ""
            for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
                try:
                    exp_iso = datetime.strptime(target_expiry, fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue

            result = {
                "symbol": symbol,
                "spot_price": spot_price,
                "expiry": target_expiry,
                "expiry_iso": exp_iso,
                "timestamp": records.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "strikes": records.get("data", []),
            }
            self._last_fetch_time[cache_key] = now
            self._cached_results[cache_key] = result
            self._cached_results[f"{symbol}|{target_expiry}"] = result
            return result
        except Exception as exc:
            logger.error(f"Error fetching NSE option chain for {symbol}: {exc}")
            return None

    def _sync_chain_to_cache(
        self,
        sym: str,
        chain_data: dict[str, Any],
        symbol_formatter: Any,
        tick_cache: Any,
        jnl: PaperJournal,
        open_pos_attr_map: dict[tuple[str, float, str], list[dict[str, Any]]],
        spots_synced: dict[str, float],
        updated_pos_symbols: set[str],
    ) -> int:
        """Process a normalized option chain snapshot into LiveTickCache and PaperJournal."""
        spot = float(chain_data.get("spot_price") or 0.0)
        exp = str(chain_data.get("expiry") or "")
        exp_iso = str(chain_data.get("expiry_iso") or "")
        if not exp_iso and exp:
            for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
                try:
                    exp_iso = datetime.strptime(exp.strip()[:11], fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
        ts = chain_data.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        updated_count = 0

        if spot > 0:
            spots_synced[sym] = spot
            tick_cache.update_tick(
                sym,
                {
                    "symbol": sym,
                    "last_price": spot,
                    "is_fresh": True,
                    "timestamp": ts,
                },
            )

        for row in chain_data.get("strikes", []):
            strike = float(row.get("strikePrice", 0.0))
            for opt_type in ("CE", "PE"):
                sub_row = row.get(opt_type)
                if not sub_row:
                    continue

                ltp = float(sub_row.get("lastPrice", 0.0))
                bid = float(sub_row.get("buyPrice1") or ltp or 0.0)
                ask = float(sub_row.get("sellPrice1") or ltp or 0.0)
                iv = float(sub_row.get("impliedVolatility", 0.0))
                oi = int(sub_row.get("openInterest", 0))
                if ltp <= 0 and bid <= 0 and ask <= 0:
                    continue

                std_sym = symbol_formatter(sym, exp, strike, opt_type)
                attr_key = f"{sym.upper()}|{float(strike)}|{opt_type.upper()}"
                tick_data = {
                    "symbol": std_sym,
                    "underlying": sym,
                    "strike": strike,
                    "option_type": opt_type,
                    "last_price": ltp,
                    "bid": bid,
                    "ask": ask,
                    "close": ltp,
                    "implied_volatility": iv / 100.0 if iv > 1.0 else iv,
                    "open_interest": oi,
                    "is_fresh": True,
                    "timestamp": ts,
                }
                tick_cache.update_tick(std_sym, tick_data)
                tick_cache.update_tick(attr_key, tick_data)
                updated_count += 1

                # Match open positions by (underlying, strike, option_type) and exact expiry
                match_key = (sym.upper(), strike, opt_type.upper())
                if match_key in open_pos_attr_map and ltp > 0:
                    for matched_pos in open_pos_attr_map[match_key]:
                        pos_exp = str(matched_pos.get("expiry", ""))[:10]
                        if exp_iso and pos_exp and pos_exp != exp_iso:
                            continue
                        pos_sym = matched_pos["symbol"]
                        custom_tick = tick_data.copy()
                        custom_tick["symbol"] = pos_sym
                        tick_cache.update_tick(pos_sym, custom_tick)
                        jnl.update_current_price(pos_sym, ltp)
                        updated_pos_symbols.add(pos_sym)

        return updated_count

    def sync_to_tick_cache(
        self,
        symbols: list[str] = ["NIFTY", "BANKNIFTY", "FINNIFTY"],
        journal: PaperJournal | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Pull latest delayed quotes from NSE & MCX and update LiveTickCache & PaperJournal.
        Matches both exact contract symbols and open position attributes (underlying, strike, option_type).
        """
        from studytrade.data.fetchers.mcx_delayed import MCX_SYMBOLS, get_mcx_delayed_fetcher

        mcx_fetcher = get_mcx_delayed_fetcher()
        if force:
            self._last_fetch_time.clear()
            mcx_fetcher.clear_cache()

        tick_cache = get_live_tick_cache()
        updated_count = 0
        jnl = journal or PaperJournal()

        open_positions = jnl.get_open_positions()

        # Build attribute lookup for open positions: (underlying, strike, opt_type) -> list of pos dicts
        open_pos_attr_map: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
        for p in open_positions:
            und = str(p.get("underlying_symbol", "")).upper()
            stk = float(p.get("strike", 0.0))
            ot = str(p.get("option_type", "")).upper()
            key = (und, stk, ot)
            open_pos_attr_map.setdefault(key, []).append(p)

        spots_synced: dict[str, float] = {}
        updated_pos_symbols: set[str] = set()

        # 1. Fetch NSE Equity Indices (only during NSE hours unless forced) and MCX Commodities in parallel
        nse_syms = [s for s in symbols if s.upper() not in MCX_SYMBOLS] if (force or _is_nse_market_open_ist()) else []
        mcx_targets: set[tuple[str, str | None]] = {("CRUDEOILM", None), ("NATURALGAS", None)}
        for p in open_positions:
            und = str(p.get("underlying_symbol", "")).upper()
            if und in MCX_SYMBOLS:
                exp_str = str(p.get("expiry", ""))[:10] or None
                mcx_targets.add((und, exp_str))
        mcx_list = sorted(mcx_targets, key=lambda x: (x[0], x[1] or ""))

        nse_results: list[tuple[str, dict[str, Any] | None]] = []
        mcx_results: list[tuple[str, dict[str, Any] | None]] = []

        with ThreadPoolExecutor(max_workers=6) as pool:
            nse_futs = {pool.submit(self.fetch_multi_expiry_chains, sym): sym for sym in nse_syms}
            mcx_futs = {pool.submit(mcx_fetcher.fetch_option_chain, sym, exp, force): sym for sym, exp in mcx_list}
            for fut, sym in nse_futs.items():
                try:
                    for ch in fut.result() or []:
                        nse_results.append((sym, ch))
                except Exception as exc:
                    logger.warning("NSE parallel fetch error for %s: %s", sym, exc)
            for fut, sym in mcx_futs.items():
                try:
                    mcx_results.append((sym, fut.result()))
                except Exception as exc:
                    logger.warning("MCX parallel fetch error for %s: %s", sym, exc)

        for sym, chain_data in nse_results:
            if chain_data:
                updated_count += self._sync_chain_to_cache(
                    sym, chain_data, self.format_contract_symbol, tick_cache, jnl,
                    open_pos_attr_map, spots_synced, updated_pos_symbols,
                )

        fetched_mcx_keys: set[tuple[str, str]] = set()
        for sym, chain_data in mcx_results:
            if chain_data:
                resolved_exp = str(chain_data.get("expiry", ""))
                if (sym, resolved_exp) in fetched_mcx_keys:
                    continue
                fetched_mcx_keys.add((sym, resolved_exp))
                updated_count += self._sync_chain_to_cache(
                    sym, chain_data, mcx_fetcher.format_contract_symbol, tick_cache, jnl,
                    open_pos_attr_map, spots_synced, updated_pos_symbols,
                )

        # 3. Fallback BSM MTM only for open MCX positions that were not returned by live MCX API
        missing_mcx = [
            p for p in open_positions
            if str(p.get("underlying_symbol", "")).upper() in MCX_SYMBOLS
            and p.get("symbol") not in updated_pos_symbols
        ]
        if missing_mcx:
            try:
                import pandas as pd
                from studytrade.constants import OptionType
                from studytrade.data.store import DataStore
                from studytrade.math.bsm import bsm_price

                store = DataStore()
                for p in missing_mcx:
                    und = str(p.get("underlying_symbol", "")).upper()
                    pos_sym = str(p.get("symbol", ""))
                    stk = float(p.get("strike", 0.0))
                    ot = str(p.get("option_type", "CE")).upper()
                    exp_str = str(p.get("expiry", ""))

                    spot_df = store.load_spot(und)
                    cur_spot = float(spot_df["close"].iloc[-1]) if not spot_df.empty else (7735.0 if und == "CRUDEOILM" else 334.5)
                    spots_synced.setdefault(und, cur_spot)
                    iv_val = 0.50 if und == "CRUDEOILM" else 0.55

                    try:
                        dtes = max(1.0, float((pd.to_datetime(exp_str).date() - datetime.now().date()).days)) if exp_str else 19.0
                    except Exception:
                        dtes = 19.0
                    theo = bsm_price(OptionType.CALL if ot == "CE" else OptionType.PUT, cur_spot, stk, dtes / 365.0, 0.07, iv_val)
                    fallback_ltp = round(float(theo), 2)

                    tick_cache.update_tick(
                        pos_sym,
                        {
                            "symbol": pos_sym,
                            "underlying": und,
                            "strike": stk,
                            "option_type": ot,
                            "last_price": fallback_ltp,
                            "bid": round(fallback_ltp * 0.99, 2),
                            "ask": round(fallback_ltp * 1.01, 2),
                            "close": fallback_ltp,
                            "implied_volatility": iv_val,
                            "is_fresh": False,
                            "timestamp": datetime.now().isoformat(),
                        },
                    )
                    jnl.update_current_price(pos_sym, fallback_ltp)
                    updated_count += 1
            except Exception as e:
                logger.warning("Error syncing fallback commodity open positions: %s", e)

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._last_sync_stats = {
            "last_synced": now_str,
            "ticks_updated": updated_count,
            "spots": spots_synced,
            "status": "ACTIVE" if updated_count > 0 else "NO_DATA",
        }
        return self._last_sync_stats

    @property
    def sync_stats(self) -> dict[str, Any]:
        return self._last_sync_stats


_fetcher_instance: NSEOptionChainFetcher | None = None


def get_nse_delayed_fetcher() -> NSEOptionChainFetcher:
    """Singleton getter for NSEOptionChainFetcher."""
    global _fetcher_instance
    if _fetcher_instance is None:
        _fetcher_instance = NSEOptionChainFetcher()
    return _fetcher_instance


def _to_nse_expiry(expiry_str: str | None) -> str | None:
    """Convert YYYY-MM-DD expiry string to NSE DD-Mon-YYYY format if needed."""
    if not expiry_str:
        return None
    s = expiry_str.strip()[:10]
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%d-%b-%Y")
        except ValueError:
            continue
    return expiry_str.strip()


def overlay_live_nse_on_chain(
    symbol: str,
    spot_close: float,
    opt_slice: Any,
    expiry_str: str | None = None,
    cache_only: bool = False,
) -> tuple[float, Any]:
    """
    Overlay live/delayed NSE option chain quotes (LTP, bid, ask, OI, volume, IV)
    onto a DataStore option slice and warm LiveTickCache.
    """
    sym = symbol.upper().strip()
    if opt_slice is None or opt_slice.empty:
        return spot_close, opt_slice

    fetcher = get_nse_delayed_fetcher()
    nse_exp = _to_nse_expiry(expiry_str)
    if not nse_exp and "expiry" in opt_slice.columns:
        try:
            nse_exp = _to_nse_expiry(str(opt_slice["expiry"].min())[:10])
        except Exception:
            nse_exp = None

    chain = fetcher.get_cached_chain(sym, nse_exp) if cache_only else fetcher.fetch_index_chain(sym, nse_exp)
    if not chain or float(chain.get("spot_price") or 0.0) <= 0:
        return spot_close, opt_slice

    live_spot = float(chain["spot_price"])
    exp_str = str(chain.get("expiry") or "")
    ts_str = chain.get("timestamp") or datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    tick_cache = get_live_tick_cache()

    quote_lookup: dict[tuple[float, str], dict[str, Any]] = {}
    for row in chain.get("strikes", []):
        strike = round(float(row.get("strikePrice") or 0.0), 2)
        for ot in ("CE", "PE"):
            leg = row.get(ot)
            if not leg:
                continue
            ltp = float(leg.get("lastPrice") or 0.0)
            if ltp <= 0:
                continue
            quote_lookup[(strike, ot)] = leg
            std_sym = fetcher.format_contract_symbol(sym, exp_str, strike, ot)
            attr_key = f"{sym}|{float(strike)}|{ot}"
            nse_tick = {
                "symbol": std_sym,
                "underlying": sym,
                "strike": strike,
                "option_type": ot,
                "last_price": ltp,
                "bid": float(leg.get("buyPrice1") or ltp),
                "ask": float(leg.get("sellPrice1") or ltp),
                "close": ltp,
                "open_interest": int(leg.get("openInterest") or 0),
                "volume": int(leg.get("totalTradedVolume") or 0),
                "is_fresh": True,
                "timestamp": ts_str,
            }
            tick_cache.update_tick(std_sym, nse_tick)
            tick_cache.update_tick(attr_key, nse_tick)

    tick_cache.update_tick(
        sym,
        {
            "symbol": sym,
            "last_price": live_spot,
            "is_fresh": True,
            "timestamp": ts_str,
        },
    )

    if not quote_lookup:
        return live_spot, opt_slice

    df = opt_slice.copy()
    for idx, r in df.iterrows():
        key = (round(float(r.get("strike", 0.0)), 2), str(r.get("option_type", "")).upper())
        leg = quote_lookup.get(key)
        if not leg:
            continue
        ltp = float(leg["lastPrice"])
        df.at[idx, "close"] = ltp
        if "bid" in df.columns:
            df.at[idx, "bid"] = float(leg.get("buyPrice1") or ltp)
        if "ask" in df.columns:
            df.at[idx, "ask"] = float(leg.get("sellPrice1") or ltp)
        if "open_interest" in df.columns and int(leg.get("openInterest") or 0) > 0:
            df.at[idx, "open_interest"] = int(leg["openInterest"])
        if "volume" in df.columns and int(leg.get("totalTradedVolume") or 0) > 0:
            df.at[idx, "volume"] = int(leg["totalTradedVolume"])
        if "implied_volatility" in df.columns and float(leg.get("impliedVolatility") or 0.0) > 0:
            iv_val = float(leg["impliedVolatility"]) / 100.0
            if iv_val > 0.01:
                df.at[idx, "implied_volatility"] = round(iv_val, 4)

    return live_spot, df
