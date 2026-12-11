"""Run the December 8 MManager policy for service, history ingestion, or decision export."""
from continual_harness.policy import CURRENT_POLICY
from run_continual_tf import main


if __name__ == "__main__":
    main(default_policy=CURRENT_POLICY)
