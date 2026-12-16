"""Fit and verify one T800 Pro motion in a fresh directory, then render it."""

import argparse
import json
import os
import re
import runpy
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recipe", help="trusted Python file defining make_score(), or sidestep, basketball, box_lift"
    )
    parser.add_argument(
        "--out", type=Path, help="new directory (default: unique run under build/vibe-motion)"
    )
    parser.add_argument("--data-only", action="store_true", help="fit and validate without video encoding")
    parser.add_argument("--style", choices=("supermimic", "lab"), default="supermimic")
    parser.add_argument("--verbose", action="store_true", help="show solver residuals")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires Python assertions. Run without -O.")
    if args.out and args.out.exists():
        parser.error(f"Choose a new output directory. Already exists: {args.out}")

    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np

    from vibe import replay  # Select the EGL provider before importing MuJoCo.
    from vibe.collision import gaps
    from vibe.generate import SCORES, export
    from vibe.score import Score
    from vibe.solve import solve
    from vibe.verify import check_assets, check_clip, check_media, check_score, digest

    recipe = Path(args.recipe)
    if args.recipe in SCORES:
        score = SCORES[args.recipe]()
    else:
        if recipe.suffix != ".py" or not recipe.is_file():
            parser.error("Expected a local .py recipe or one of " + ", ".join(SCORES))
        factory = runpy.run_path(str(recipe)).get("make_score")
        if not callable(factory):
            parser.error("Recipe must define make_score()")
        score = factory()
        if not isinstance(score, Score) or not re.fullmatch(r"[a-z][a-z0-9_-]*", score.name):
            parser.error("Return Score with a lowercase ASCII name, e.g. wave_02")
        if score.name in SCORES:
            parser.error("Give the variant its own name to distinguish it from a delivered motion")
    check_score(score)
    report = {"type": "synthetic_kinematics", "assets": check_assets()}
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True)
    else:
        base = root / "build" / "vibe-motion"
        base.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix=score.name + "-", dir=base))
    print("Run", out, flush=True)
    if args.recipe in SCORES:
        report["builtin"] = args.recipe
    else:
        source = out / "recipe.py"
        shutil.copyfile(recipe, source)
        report["recipe_sha256"] = digest(source)

    path = out / f"{score.name}.npz"
    export(path, score, solve(score, extra=gaps, verbose=args.verbose))
    report["motion"] = {score.name: check_clip(path, score=score)}
    if not args.data_only:
        preview = path.with_suffix(".gif")
        with np.load(path, allow_pickle=False) as clip:
            replay.render_gif(clip, preview, args.style)
        report["style"] = args.style
        report["previews"] = {preview.name: check_media(preview, score.n)}
    target = out / "validation.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("PASS", target)


if __name__ == "__main__":
    main()
