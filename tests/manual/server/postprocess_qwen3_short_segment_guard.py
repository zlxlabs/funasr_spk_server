"""对离线 PoC JSON 运行生产 short-segment guard。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.core.qwen3.postprocess import apply_short_segment_guard, drop_tiny_segments, is_backchannel


def main() -> None:
    """保留历史 CLI 参数和统计 JSON 字段。"""
    ap = argparse.ArgumentParser(description="Short-segment guard for Qwen3 PoC speaker labels")
    ap.add_argument("input_json", type=Path)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--short-drop-sec", type=float, default=0.3)
    ap.add_argument("--aba-max-mid-sec", type=float, default=1.5)
    ap.add_argument("--no-merge-same", action="store_true")
    args = ap.parse_args()

    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    segments = payload.get("segments") or []
    # 单独取得 drop 后的快照，以保留历史 backchannel 计数字段。
    dropped, _ = drop_tiny_segments(segments, args.short_drop_sec, max_gap_sec=0.05)
    smoothed, stats = apply_short_segment_guard(
        segments, short_drop_sec=args.short_drop_sec,
        aba_max_mid_sec=args.aba_max_mid_sec, merge_same=False,
    )
    backchannel_changes = sum(
        str(before.get("speaker")) != str(after.get("speaker")) and is_backchannel(before.get("text") or "")
        for before, after in zip(dropped, smoothed)
    )
    result, final_stats = apply_short_segment_guard(
        segments, short_drop_sec=args.short_drop_sec,
        aba_max_mid_sec=args.aba_max_mid_sec, merge_same=not args.no_merge_same,
    )
    stats_log = {"input_segments": len(segments), **stats["drop"],
                 "after_drop_segments": len(dropped), "aba_changed": stats["aba"]["changed"],
                 "aba_backchannel_changes": backchannel_changes, "after_aba_segments": len(smoothed)}
    if not args.no_merge_same:
        stats_log.update(merge_same_count=final_stats["merge"]["merged"], after_merge_segments=len(result))
    new_payload = dict(payload)
    new_payload["segments"] = result
    summary = dict(new_payload.get("summary") or {})
    summary["short_segment_guard"] = {"source_json": str(args.input_json),
        "short_drop_sec": args.short_drop_sec, "aba_max_mid_sec": args.aba_max_mid_sec, **stats_log}
    new_payload["summary"] = summary
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(new_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats_log, ensure_ascii=False, indent=2))
    print(f"[out] {args.out_json}")


if __name__ == "__main__":
    main()
