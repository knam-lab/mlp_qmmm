"""Explicit layout-checked training commands. The shared CLI also reads trainer.mode."""
from .__main__ import main


def static():
    main("trainer-static")


def flex():
    main("trainer-flex")


def staticv4():
    main("trainer-staticv4")


def flexv4():
    main("trainer-flexv4")


if __name__ == "__main__":
    main()
