"""
Copyright (C) 2022 OceanDataLab
author: Lucile Gaultier
"""

import sys
import argparse
import logging
import stereoid.oceans.run_scenario as run_scenario


def setup_arg_parser():
    """Create the argument parser shared by the workbench command-line tools.

    Returns
    -------
    argparse.ArgumentParser
        Parser with an optional positional ``params_file`` argument and a
        ``--debug`` flag that enables debug-level logging.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "params_file",
        nargs="?",
        type=str,
        default=None,
        help="Path of the parameters file",
    )
    parser.add_argument(
        "--debug", action="store_true", default=False, help="Display debug log messages"
    )
    return parser



def run_harmony_fwd():
    """
    Parse the forward-model command line and run the Harmony workbench.

    Parameters
    ----------
    None

    Returns
    -------
    None
        The function exits the process with status 0 after a successful run.
    """
    main_logger = logging.getLogger()
    main_logger.handlers = []
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    main_logger.addHandler(handler)
    main_logger.setLevel(logging.INFO)

    parser = setup_arg_parser()
    args = parser.parse_args()
    if args.params_file is None:
        main_logger.error("Please specify a parameter file")
        sys.exit(1)
    if args.debug is True:
        main_logger.setLevel(logging.DEBUG)

    file_param = args.params_file
    #p = tools.load_python_file(file_param)
    try:
        run_scenario.run_stereoid_fwd(file_param)  # , args.die_on_error)
    except KeyboardInterrupt:
        main_logger.error("\nInterrupted by user (Ctrl+C)")
        sys.exit(1)
    sys.exit(0)


def compute_lut():
    """
    Run the scientific workbench for Harmony.
    """
    main_logger = logging.getLogger()
    main_logger.handlers = []
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    main_logger.addHandler(handler)
    main_logger.setLevel(logging.INFO)

    parser = setup_arg_parser()
    args = parser.parse_args()
    if args.params_file is None:
        main_logger.error("Please specify a parameter file")
        sys.exit(1)
    if args.debug is True:
        main_logger.setLevel(logging.DEBUG)

    file_param = args.params_file
    #p = tools.load_python_file(file_param)
    try:
        run_scenario.compute_lut(file_param)  # , args.die_on_error)
    except KeyboardInterrupt:
        main_logger.error("\nInterrupted by user (Ctrl+C)")
        sys.exit(1)
    sys.exit(0)


def run_harmony_inv():
    """
    Parse the inversion command line and run the Harmony workbench.

    Parameters
    ----------
    None

    Returns
    -------
    None
        The function exits the process after the inversion completes.

    The command reads the inversion configuration path and delegates the
    retrieval workflow to ``run_scenario.run_inversion``.
    """
    main_logger = logging.getLogger()
    main_logger.handlers = []
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    main_logger.addHandler(handler)
    main_logger.setLevel(logging.INFO)

    parser = setup_arg_parser()
    args = parser.parse_args()
    if args.params_file is None:
        main_logger.error("Please specify a parameter file")
        sys.exit(1)
    if args.debug is True:
        main_logger.setLevel(logging.DEBUG)

    file_param = args.params_file
    #p = tools.load_python_file(file_param)
    try:
        run_scenario.run_inversion(file_param)  # , args.die_on_error)
    except KeyboardInterrupt:
        main_logger.error("\nInterrupted by user (Ctrl+C)")
        sys.exit(1)
    sys.exit(0)