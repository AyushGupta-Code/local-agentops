"""Process one durable evaluation job; run multiple processes for local concurrency."""

import argparse
from threading import Event, Thread

from app.core.config import get_settings
from app.evaluation.agents import AgentEvaluator
from app.evaluation.jobs import EvaluationQueue
from app.orchestration.runtime import AgentRuntime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Exit after one claim")
    args = parser.parse_args()
    queue = EvaluationQueue(get_settings().resolve_eval_data_path("jobs.sqlite"))
    stop = Event()
    try:
        while True:
            job = queue.claim()
            if job is None:
                if args.once:
                    return 0
                stop.wait(1)
                continue
            heartbeat_stop = Event()

            def heartbeat(
                job_id: str = job["id"], token: str = job["token"], done: Event = heartbeat_stop
            ) -> None:
                while not done.wait(15):
                    if not queue.renew(job_id, token):
                        return

            thread = Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                report = AgentEvaluator(AgentRuntime()).run(job["suite"])
                saved = queue.finish(job["id"], job["token"], result=report.model_dump_json())
            except Exception as exc:
                saved = queue.finish(job["id"], job["token"], error=type(exc).__name__)
            finally:
                heartbeat_stop.set()
                thread.join()
            if args.once:
                return 0 if saved else 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
