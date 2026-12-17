"""`nn-rag train`: mlx_lm.lora plus a line with peak memory and speed.

mlx-lm measures peak memory but its progress display does not show it, and
`mlx_lm.lora` has no option to add a callback. So this runs mlx_lm.lora's
own command line, with our callback added to its reporting callbacks.
"""

import sys


def main(argv: list[str]) -> None:
    from mlx_lm import lora
    from mlx_lm.tuner.callbacks import TrainingCallback

    class ReportCallback(TrainingCallback):
        def __init__(self, wrapped: TrainingCallback | None):
            self.wrapped = wrapped

        def on_train_loss_report(self, info: dict) -> None:
            print(
                f"  iter {info['iteration']}: peak memory "
                f"{info['peak_memory']:.1f} GB, "
                f"{info['iterations_per_second']:.2f} it/s, "
                f"lr {info['learning_rate']:.1e}",
                flush=True,
            )
            if self.wrapped:
                self.wrapped.on_train_loss_report(info)

        def on_val_loss_report(self, info: dict) -> None:
            print(
                f"  iter {info['iteration']}: val loss {info['val_loss']:.3f} "
                f"in {info['val_time']:.0f} s",
                flush=True,
            )
            if self.wrapped:
                self.wrapped.on_val_loss_report(info)

    reporting = lora.get_reporting_callbacks
    lora.get_reporting_callbacks = lambda *a, **kw: ReportCallback(reporting(*a, **kw))
    sys.argv = ["mlx_lm.lora", "--train", *argv]
    lora.main()
