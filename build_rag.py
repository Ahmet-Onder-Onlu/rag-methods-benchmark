from src.cli import build_parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    from src.pipeline import run_build_pipeline

    run_build_pipeline(args.config, args=args)
