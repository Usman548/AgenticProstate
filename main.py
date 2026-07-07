"""AgenticProstate entry point for Task05 Prostate segmentation."""

import argparse

from agenticprostate.agent.coordinator import AgentCoordinator
from agenticprostate.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="AgenticProstate prostate MRI segmentation workflow")
    parser.add_argument(
        "--mode",
        choices=["full", "inspect", "train", "evaluate", "predict", "report", "agent"],
        default="full",
        help="Workflow mode",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--query", type=str, default="Run the full prostate segmentation pipeline.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config()
    if args.epochs is not None:
        config.num_epochs = args.epochs

    coordinator = AgentCoordinator(config)

    if args.mode == "full":
        report = coordinator.run_full_pipeline(num_epochs=config.num_epochs)
    elif args.mode == "inspect":
        report = coordinator.tools.inspect_dataset()
    elif args.mode == "train":
        report = coordinator.tools.run_training(num_epochs=config.num_epochs)
    elif args.mode == "evaluate":
        report = coordinator.tools.run_evaluation()
    elif args.mode == "predict":
        report = coordinator.tools.run_test_inference()
    elif args.mode == "report":
        report = coordinator.tools.generate_report()
    elif args.mode == "agent":
        report = coordinator.run_with_llm(args.query)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    print("\n=== Workflow Result ===")
    print(report)


if __name__ == "__main__":
    main()
