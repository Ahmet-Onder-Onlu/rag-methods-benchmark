from src.benchmarking import benchmark_parser, run_benchmark


if __name__ == "__main__":
    run_benchmark(benchmark_parser().parse_args())
