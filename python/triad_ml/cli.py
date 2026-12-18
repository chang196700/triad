"""Command line interface for training and using the two Triad models."""

import argparse
import json
import sys
from pathlib import Path


def _read(path):
    value = json.load(sys.stdin) if path == "-" else json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError("request must be a JSON object")
    return value


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _softmax(logits):
    import numpy as np

    stable = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(stable)
    return weights / weights.sum(axis=-1, keepdims=True)


class OnnxEvaluator:
    def __init__(self, models):
        self.models = models

    def __call__(self, observations, beliefs=None):
        return self.evaluate_with_risk(observations, beliefs, risk_alpha=None)

    def evaluate_with_risk(self, observations, beliefs=None, *, risk_alpha):
        from .encoding import encode_positions

        inputs = encode_positions(observations, beliefs)
        policy, wdl = (self.models.move(inputs) if risk_alpha is None
                       else self.models.move(inputs, risk_alpha))
        return _softmax(policy), _softmax(wdl)

    def decks(self, rows):
        from .runtime import encode_openings

        # Separate model calls keep the memory bound independent of the number
        # of enumerated setup branches or draft candidates in the request.
        import numpy as np

        return np.concatenate([_softmax(self.models.deck(*encode_openings(rows[i:i + 256])))
                               for i in range(0, len(rows), 256)])


def _rank(args):
    from .decks import rank_decks
    from .onnx_backend import OnnxModels

    models = OnnxEvaluator(OnnxModels(args.models, args.device))
    return rank_decks(_read(args.request), models.decks, samples=args.samples, seed=args.seed)


def _recommend(args):
    from .onnx_backend import OnnxModels
    from .play import recommend
    from .reward import STANDARD_REWARD, reward_from_config

    models = OnnxEvaluator(OnnxModels(args.models, args.device))
    request = _read(args.request)
    settings = args.models / "configuration.json"
    configuration = json.loads(settings.read_text()) if settings.is_file() else {}
    risk_alpha = request.get("risk_alpha") if args.risk_alpha is None else args.risk_alpha
    reward, tolerance = STANDARD_REWARD, None
    if risk_alpha is not None:
        if args.rewards is not None or args.win_preference is not None:
            raise ValueError("risk_alpha cannot be combined with --rewards or --win-preference")
    else:
        if args.rewards is not None:
            configuration["rewards"] = args.rewards
        tolerance = configuration.get("win_preference") if args.win_preference is None else args.win_preference
        reward = reward_from_config(configuration)
        if configuration.get("rewards") is None and tolerance is None:
            risk_alpha = configuration.get("risk_training", {}).get("default_alpha")
    if args.direct and risk_alpha is not None and not models.models.risk_conditioned:
        raise ValueError("direct risk-conditioned play needs an ONNX model with a risk_alpha input")
    return recommend(request, models, seed=args.seed, particles=args.samples,
                     depth=args.depth, iterations=args.iterations, simulations=args.simulations,
                     reward=reward, win_tolerance=tolerance, risk_alpha=risk_alpha, direct=args.direct)


def _train(args):
    from .experiment import run_experiment

    return run_experiment(args)


def _evaluate_strict(args):
    from .strict_evaluation import run_strict_evaluation

    return run_strict_evaluation(args)


def _distill(args):
    from .distill_experiment import run_distillation

    return run_distillation(args)


def _train_decks(args):
    from .deck_experiment import run_deck_training

    return run_deck_training(args)


def _train_risk(args):
    from .risk_experiment import run_risk_training

    return run_risk_training(args)


def _train_direct_win(args):
    from .direct_win_experiment import run_direct_win

    return run_direct_win(args)


def _self_play(args):
    from .selfplay_experiment import run_selfplay

    return run_selfplay(args)


def _export(args):
    from .onnx_backend import export_models
    from .training import load_models

    move, deck = load_models(args.checkpoint, "cpu")
    files = export_models(move, deck, args.output)
    return {"models": [str(path) for path in files]}


def _parser():
    parser = argparse.ArgumentParser(prog="triad-ml")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn, help_text in (
        ("rank-decks", _rank, "rank five-card decks for both starting roles"),
        ("recommend", _recommend, "recommend a legal move using PUCT or ReBeL"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("request", help="JSON file or - for stdin")
        cmd.add_argument("--models", type=Path, required=True, help="directory of exported ONNX files")
        cmd.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--samples", type=_positive, default=64)
        cmd.set_defaults(function=fn)
        if name == "recommend":
            cmd.add_argument("--depth", type=_positive, default=2)
            cmd.add_argument("--iterations", type=_positive, default=32)
            cmd.add_argument("--simulations", type=_positive, default=64)
            cmd.add_argument("--rewards", type=float, nargs=3, metavar=("WIN", "DRAW", "LOSS"))
            cmd.add_argument("--win-preference", type=float, metavar="MAX_SCORE_DROP")
            cmd.add_argument("--risk-alpha", type=float, metavar="ALPHA",
                             help="evaluate moves with P(win) + ALPHA * P(draw), ALPHA in [0, 1]")
            cmd.add_argument("--direct", action="store_true",
                             help="choose the highest legal network score without searching the current move")

    cmd = commands.add_parser("train", help="generate labels, train, evaluate and export the models")
    cmd.add_argument("--output", type=Path, default=Path("runs/reference"))
    cmd.add_argument("--initialize-from", type=Path, help="warm-start from another run's final.pt")
    cmd.add_argument("--preset", choices=("reference", "smoke"), default="reference")
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--seed", type=int, default=42)
    cmd.add_argument("--workers", type=_positive, default=12)
    cmd.add_argument("--move-labels", type=_positive)
    cmd.add_argument("--deck-labels", type=_positive)
    cmd.add_argument("--rounds", type=_positive)
    cmd.add_argument("--games", type=_positive)
    cmd.add_argument("--exact-nodes", type=_positive)
    cmd.add_argument("--simulations", type=_positive)
    cmd.add_argument("--depth", type=_positive)
    cmd.add_argument("--iterations", type=_positive)
    cmd.add_argument("--eval-games", type=_positive)
    cmd.add_argument("--augment-moves", type=int, choices=range(8), default=0,
                     help="extra rotated or reflected examples per eligible move row")
    cmd.add_argument("--rollout-search-multiplier", type=_positive, default=1,
                     help="multiply reinforcement search budgets while keeping evaluation budgets fixed")
    cmd.add_argument("--mix", type=float, nargs=5, metavar=("OPT", "SELF", "HIST", "EPS", "RAND"))
    cmd.add_argument("--epsilon-range", type=float, nargs=2, default=(0.0, 1.0), metavar=("MIN", "MAX"))
    cmd.add_argument("--rewards", type=float, nargs=3, metavar=("WIN", "DRAW", "LOSS"),
                     help="learner PUCT and ReBeL terminal payoffs from the search root's view")
    cmd.add_argument("--win-preference", type=float, metavar="MAX_SCORE_DROP",
                     help="favor higher win probability within this tolerance of the best standard score")
    cmd.set_defaults(function=_train)

    cmd = commands.add_parser("evaluate-strict", help="measure strict wins with frozen reference opponents")
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--workers", type=_positive, default=1)
    cmd.add_argument("--seed", type=int)
    cmd.add_argument("--games", type=_positive)
    cmd.add_argument("--report", type=Path)
    cmd.add_argument("--learner-search", choices=("strict-win", "rebel", "network"), default="strict-win",
                     help="choose the strict-win planner, ReBeL, or direct legal policy-logit argmax")
    cmd.set_defaults(function=_evaluate_strict)

    cmd = commands.add_parser("distill", help="teach direct network moves to imitate search")
    cmd.add_argument("--source", required=True, type=Path)
    cmd.add_argument("--output", required=True, type=Path)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--rollout-device", action="append")
    cmd.add_argument("--workers", type=_positive, default=12)
    cmd.add_argument("--seed", type=int, default=20261127)
    cmd.add_argument("--games", type=_positive, default=400)
    cmd.add_argument("--validation-games", type=_positive, default=88)
    cmd.add_argument("--epochs", type=_positive, default=16)
    cmd.add_argument("--batch-size", type=_positive, default=64)
    cmd.add_argument("--lr", type=float, default=4e-4)
    cmd.add_argument("--value-weight", type=float, default=2.0)
    cmd.add_argument("--augment-moves", type=int, choices=range(8), default=1)
    cmd.set_defaults(function=_distill)

    cmd = commands.add_parser("train-decks", help="fit and benchmark the deck model on grouped openings")
    cmd.add_argument("--source", required=True, type=Path, help="existing run containing final.pt")
    cmd.add_argument("--output", required=True, type=Path)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--seed", type=int, default=20261210)
    cmd.add_argument("--workers", type=_positive, default=24)
    cmd.add_argument("--train-groups", type=_positive, default=3200)
    cmd.add_argument("--validation-groups", type=_positive, default=480)
    cmd.add_argument("--calibration-groups", type=_positive, default=480)
    cmd.add_argument("--test-groups", type=_positive, default=640)
    cmd.add_argument("--candidates", type=_positive, default=6)
    cmd.add_argument("--exact-nodes", type=_positive, default=2_000_000)
    cmd.add_argument("--observed-groups", type=int, default=320,
                     help="training groups labeled with frozen ReBeL rollouts, or 0")
    cmd.add_argument("--observed-repeats", type=_positive, default=8,
                     help="ReBeL games per candidate and starting role")
    cmd.add_argument("--epochs", type=_positive, default=50)
    cmd.add_argument("--batch-size", type=_positive, default=192)
    cmd.add_argument("--lr", type=float, default=8e-4)
    cmd.add_argument("--ranking-weight", type=float, default=0.5)
    cmd.set_defaults(function=_train_decks)

    cmd = commands.add_parser("train-risk", help="distill continued-search experts into a risk-conditioned move model")
    cmd.add_argument("--source", required=True, type=Path, help="existing run containing final.pt and supervised.pt")
    cmd.add_argument("--output", required=True, type=Path)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--rollout-device", default="cpu")
    cmd.add_argument("--workers", type=_positive, default=24)
    cmd.add_argument("--seed", type=int, default=20261217)
    cmd.add_argument("--rounds", type=_positive, default=2)
    cmd.add_argument("--games", type=_positive, default=512, help="expert rollout games per round")
    cmd.add_argument("--validation-games", type=_positive, default=100)
    cmd.add_argument("--test-games", type=_positive, default=120)
    cmd.add_argument("--alphas", type=float, nargs="+", default=(0, 0.25, 0.5, 0.75, 1))
    cmd.add_argument("--positions-per-match", type=_positive, default=3)
    cmd.add_argument("--base-simulations", type=_positive, default=12)
    cmd.add_argument("--extra-simulations", type=_positive, default=60)
    cmd.add_argument("--depth", type=_positive, default=1)
    cmd.add_argument("--base-iterations", type=_positive, default=4)
    cmd.add_argument("--extra-iterations", type=_positive, default=12)
    cmd.add_argument("--epochs", type=_positive, default=22)
    cmd.add_argument("--batch-size", type=_positive, default=128)
    cmd.add_argument("--lr", type=float, default=5e-4)
    cmd.add_argument("--value-weight", type=float, default=1.25)
    cmd.add_argument("--anchor-weight", type=float, default=0.3)
    cmd.add_argument("--action-weight", type=float, default=0.75)
    cmd.set_defaults(function=_train_risk)

    cmd = commands.add_parser("train-direct-win", help="train and select a move model on legal-argmax wins")
    cmd.add_argument("--source", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--workers", type=_positive, default=32)
    cmd.add_argument("--seed", type=int, default=20270121)
    cmd.add_argument("--alpha", type=float, default=0.5)
    cmd.add_argument("--rounds", type=_positive, default=2)
    cmd.add_argument("--games", type=_positive, default=1200, help="expert rollout games per round")
    cmd.add_argument("--focus-games", type=int, default=0, help="extra observed games against the frozen historical opponent")
    cmd.add_argument("--focus-random-games", type=int, default=0, help="extra observed games against uniform random replies")
    cmd.add_argument("--focus-depth", type=int, choices=(1, 2, 3), default=1,
                     help="lookahead depth after the candidate move in historical focused games")
    cmd.add_argument("--replay-games", type=int, default=0, help="expert games to replay from the source run")
    cmd.add_argument("--reply-features", action="store_true", help="encode belief-conditioned next-move threats")
    cmd.add_argument("--score-weight", type=float, default=0.0, help="weight the expected expert win-score gap")
    cmd.add_argument("--score-tolerance", type=float, default=1e-5, help="treat expert win estimates within this gap as tied")
    cmd.add_argument("--policy-anchor-weight", type=float, default=0.0,
                     help="preserve source policy where expert win gains are small")
    cmd.add_argument("--detach-action-score", action="store_true",
                     help="supervise action WDL without policy gradients through its score")
    cmd.add_argument("--tactical-action-wdl", action="store_true",
                     help="learn a local tactical correction to each action's WDL prediction")
    cmd.add_argument("--action-weight", type=float, default=0.35, help="weight expert per-action WDL supervision")
    cmd.add_argument("--validation-games", type=_positive, default=180)
    cmd.add_argument("--selection-games", type=_positive, default=480)
    cmd.add_argument("--test-games", type=_positive, default=1200)
    cmd.add_argument("--epochs", type=_positive, default=12)
    cmd.add_argument("--lr", type=float, default=6e-4)
    cmd.add_argument("--augment-moves", type=int, choices=range(8), default=1)
    cmd.set_defaults(function=_train_direct_win)

    cmd = commands.add_parser("self-play", help="run time-bounded self-play and train the move model")
    cmd.add_argument("--source", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--seconds", type=_positive, default=3600)
    cmd.add_argument("--rounds", type=_positive, help="maximum number of self-play updates")
    cmd.add_argument("--workers", type=_positive, default=28)
    cmd.add_argument("--games", type=_positive, default=96, help="self-play games per round")
    cmd.add_argument("--arena-games", type=_positive, default=800)
    cmd.add_argument("--readiness-games", type=int, default=0,
                     help="independent final games over two seeds, a multiple of four; zero disables")
    cmd.add_argument("--value-only", action="store_true", help="update only the state and action WDL heads")
    cmd.add_argument("--simulations", type=_positive, default=32)
    cmd.add_argument("--iterations", type=_positive, default=8)
    cmd.add_argument("--observed-share", type=float, default=0.75)
    cmd.add_argument("--lr", type=float, default=1.5e-4)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--seed", type=int, default=20271221)
    cmd.set_defaults(function=_self_play)

    cmd = commands.add_parser("export", help="export a PyTorch checkpoint to ONNX")
    cmd.add_argument("checkpoint", type=Path)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.set_defaults(function=_export)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = args.function(args)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"triad-ml: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
