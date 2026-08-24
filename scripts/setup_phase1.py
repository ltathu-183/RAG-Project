#!/usr/bin/env python3
"""Setup script for Phase 1: Evaluation Framework."""

import subprocess
import sys
import time
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(cmd, description: str):
    """Run command and log output."""
    logger.info(f"\n{'='*80}")
    logger.info(f"{description}")
    logger.info(f"{'='*80}")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=False)
        logger.info(f"✓ {description} completed successfully")
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed: {e}")
        return False


def main():
    """Setup Phase 1 evaluation framework."""
    
    project_root = Path(__file__).parent.parent.absolute()
    
    logger.info("Phase 1: Evaluation Framework Setup")
    logger.info(f"Project root: {project_root}")
    
    # Step 1: Create directories
    logger.info("\n1. Creating directory structure...")
    dirs = [
        "data/golden_datasets",
        "app/evaluation",
        "evaluations/results",
        "observability/mlflow",
    ]
    for d in dirs:
        dir_path = project_root / d
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"   ✓ Created {d}")
    
    # Step 2: Check dependencies
    logger.info("\n2. Checking required Python packages...")
    required_packages = [
        "ragas",
        "mlflow",
        "pandas",
        "langchain",
        "sentence-transformers",
    ]
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            logger.info(f"   ✓ {package} installed")
        except ImportError:
            logger.warning(f"   ✗ {package} not installed")
            logger.info(f"   Run: pip install {package}")
    
    # Step 3: Start MLflow
    logger.info("\n3. Starting MLflow service...")
    docker_cmd = "docker-compose -f docker-compose.phase1.yml up -d"
    logger.info(f"   Running: {docker_cmd}")
    
    result = subprocess.run(docker_cmd, shell=True, cwd=project_root, capture_output=True)
    if result.returncode == 0:
        logger.info("   ✓ MLflow service started")
        time.sleep(5)  # Wait for MLflow to be ready
    else:
        logger.warning("   ⚠ Could not start MLflow with Docker. Install Docker or start manually.")
        logger.info("   To start manually: mlflow server --port 5000")
    
    # Step 4: Verify golden dataset
    logger.info("\n4. Verifying golden dataset...")
    dataset_path = project_root / "data" / "golden_datasets" / "financial_qa_dataset.json"
    if dataset_path.exists():
        logger.info(f"   ✓ Golden dataset exists: {dataset_path}")
        with open(dataset_path) as f:
            import json
            data = json.load(f)
            count = len(data.get("qa_pairs", []))
            logger.info(f"   ✓ Contains {count} QA pairs")
    else:
        logger.error(f"   ✗ Golden dataset not found: {dataset_path}")
    
    # Step 5: Test evaluation script
    logger.info("\n5. Testing evaluation pipeline...")
    eval_script = project_root / "app" / "evaluation" / "run_evaluation.py"
    if eval_script.exists():
        logger.info(f"   ✓ Evaluation script found: {eval_script}")
        logger.info("   To run evaluation:")
        logger.info(f"   python {eval_script} --sample-size 5 --output-dir evaluations/results")
    else:
        logger.error(f"   ✗ Evaluation script not found: {eval_script}")
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("Phase 1 Setup Complete!")
    logger.info("="*80)
    logger.info("\nNext Steps:")
    logger.info("1. Verify MLflow is running: http://localhost:5000")
    logger.info("2. Run evaluation: python app/evaluation/run_evaluation.py")
    logger.info("3. Review results in evaluations/results/")
    logger.info("4. Monitor experiments in MLflow UI")


if __name__ == "__main__":
    main()
