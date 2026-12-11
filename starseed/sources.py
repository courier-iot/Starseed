"""Big datasets: Parquet files (local) and Hugging Face datasets (downloaded file by file, never all at once).

Both become one plain text file with one document per <|endoftext|>, which `prepare` then tokenizes as usual.

    python -m starseed prepare --source parquet --train-file "downloads/*.parquet" --text-column text
    python -m starseed prepare --source hf --dataset HuggingFaceFW/fineweb-edu --hf-path sample/10BT --max-mb 2000

Reading Parquet needs pyarrow (the setup scripts install it). A Hugging Face token is only needed for gated
datasets: set HF_TOKEN.
"""
from __future__ import annotations

import glob
import json
import os
import urllib.parse
import urllib.request

from .tokenizer import EOT

HF = "https://huggingface.co"


def _need_pyarrow():
    try:
        import pyarrow.parquet as pq  # noqa: F401
        return pq
    except ImportError:
        raise RuntimeError("reading Parquet needs pyarrow: pip install pyarrow (the setup scripts include it)") from None


def _get(url: str, timeout: float = 60):
    headers = {"User-Agent": "Starseed"}
    if os.environ.get("HF_TOKEN") and url.startswith(HF):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def hf_parquet_urls(dataset: str, config: str | None = None, split: str = "train",
                    path: str | None = None, base: str = HF) -> list[str]:
    """The dataset's Parquet files. With `path`, the files under that folder of the repo (e.g. sample/10BT);
    otherwise Hugging Face's Parquet listing for the config and split."""
    ds = urllib.parse.quote(dataset, safe="/")
    if path:
        with _get(f"{base}/api/datasets/{ds}/tree/main/{urllib.parse.quote(path.strip('/'))}?recursive=true") as r:
            items = json.load(r)
        files = sorted(i["path"] for i in items if i.get("type") == "file" and i["path"].endswith(".parquet"))
        return [f"{base}/datasets/{ds}/resolve/main/{urllib.parse.quote(f)}" for f in files]
    if config:
        with _get(f"{base}/api/datasets/{ds}/parquet/{urllib.parse.quote(config)}/{urllib.parse.quote(split)}") as r:
            return list(json.load(r))
    with _get(f"{base}/api/datasets/{ds}/parquet") as r:
        listing = json.load(r)
    if not listing:
        raise RuntimeError(f"{dataset} has no Parquet files listed; try --hf-path with the folder that holds them")
    cfg = "default" if "default" in listing else sorted(listing)[0]
    if split not in listing[cfg]:
        raise RuntimeError(f"{dataset} ({cfg}) has no '{split}' split; it has: {', '.join(listing[cfg])}")
    return list(listing[cfg][split])


def _write_docs(texts, out, limit_bytes: int, written: int) -> int:
    for t in texts:
        if t is None:
            continue
        t = str(t).replace(EOT, "").strip()
        if not t:
            continue
        chunk = (t + "\n" + EOT + "\n").encode("utf-8")
        out.write(chunk)
        written += len(chunk)
        if limit_bytes and written >= limit_bytes:
            break
    return written


def parquet_to_text(files: list[str], out_path: str, text_column: str = "text", max_mb: float | None = None) -> dict:
    pq = _need_pyarrow()
    limit = int(max_mb * 1e6) if max_mb else 0
    written, docs_files = 0, 0
    with open(out_path + ".part", "wb") as out:
        for f in files:
            pf = pq.ParquetFile(f)
            if text_column not in pf.schema_arrow.names:
                raise RuntimeError(f"{os.path.basename(f)} has no '{text_column}' column; it has: "
                                   f"{', '.join(pf.schema_arrow.names)} (use --text-column)")
            for batch in pf.iter_batches(columns=[text_column], batch_size=2048):
                written = _write_docs(batch.column(0).to_pylist(), out, limit, written)
                print(f"\r  {written / 1e6:,.0f} MB of text", end="", flush=True)
                if limit and written >= limit:
                    break
            docs_files += 1
            if limit and written >= limit:
                break
    print()
    os.replace(out_path + ".part", out_path)
    return {"files": docs_files, "mb": round(written / 1e6, 1), "path": out_path}


def local_parquet(pattern: str) -> list[str]:
    if os.path.isdir(pattern):
        pattern = os.path.join(pattern, "*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise RuntimeError(f"no Parquet files match {pattern}")
    return files


def hf_to_text(dataset: str, out_path: str, config: str | None = None, split: str = "train",
               path: str | None = None, text_column: str = "text", max_mb: float | None = 2000,
               cache_dir: str = "data/_downloads", keep: bool = False, base: str = HF) -> dict:
    """Downloads one Parquet file at a time, takes its text, and deletes it (unless keep), until max_mb."""
    from .data import download
    urls = hf_parquet_urls(dataset, config, split, path, base)
    if not urls:
        raise RuntimeError(f"no Parquet files found for {dataset}")
    print(f"  {len(urls)} Parquet file(s) listed; taking up to {max_mb or 'all'} MB of text")
    pq = _need_pyarrow()  # noqa: F841  (fail before downloading anything)
    os.makedirs(cache_dir, exist_ok=True)
    limit = int(max_mb * 1e6) if max_mb else 0
    written, used = 0, 0
    with open(out_path + ".part", "wb") as out:
        for url in urls:
            local = os.path.join(cache_dir, urllib.parse.unquote(url.rsplit("/", 1)[-1].split("?")[0]))
            download(url, local)
            try:
                r = parquet_to_text([local], out_path + ".one", text_column, (limit - written) / 1e6 if limit else None)
                with open(out_path + ".one", "rb") as one:
                    while True:
                        block = one.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
                written += int(r["mb"] * 1e6)
                used += 1
            finally:
                for p in (out_path + ".one",) + (() if keep else (local,)):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            if limit and written >= limit:
                break
    os.replace(out_path + ".part", out_path)
    return {"files": used, "mb": round(written / 1e6, 1), "path": out_path}
