"""Command-line entry point for the SheGuard AI audio intelligence pipeline."""

import argparse
import json
import logging
import sys
from typing import Optional, Sequence

from audio.audio_pipeline import AudioPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a WAV audio file using the SheGuard AI audio intelligence pipeline."
    )
    parser.add_argument(
        "audio_file",
        help="Path to the input WAV file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output the full structured result as JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    pipeline = AudioPipeline()
    try:
        result = pipeline.analyze_file(args.audio_file)
    except Exception as exc:
        logging.error("Pipeline failed: %s", exc)
        return 1

    if args.output_json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"File: {result.source_path}")
        print(
            f"Duration: {result.duration_sec:.2f}s | Windows: {result.num_windows} | "
            f"Original: {result.original_sample_rate} Hz, {result.original_channels} ch"
        )
        print(f"Final Assessment: {result.decision.assessment.value}")
        print(
            f"Playback Heuristic: {result.playback_assessment.label.value} "
            f"(live={result.playback_assessment.live_evidence:.3f}, "
            f"playback={result.playback_assessment.playback_evidence:.3f})"
        )
        print(
            f"Temporal State: {result.temporal_assessment.state.value} "
            f"(aggregated={result.temporal_assessment.aggregated_evidence:.3f}, "
            f"peak={result.temporal_assessment.peak_evidence:.3f}, "
            f"consecutive={result.temporal_assessment.consecutive_distress_windows})"
        )
        print("Top Sound Classes:")
        for label, score in result.top_predictions[:5]:
            print(f"  - {label}: {score:.3f}")
        print(f"Explanation: {result.decision.explanation}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
