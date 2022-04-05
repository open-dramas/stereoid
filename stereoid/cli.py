"""
Copyright (C) 2022 OceanDataLab
author: Lucile Gaultier
"""

import sys
import argparse
import logging

import stereoid.utils.tools as tools
import stereoid.oceans.run_scenario as run_scenario


def setup_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('params_file', nargs='?', type=str, default=None,
                        help='Path of the parameters file')
    parser.add_argument('--debug', action='store_true', default=False,
                        help='Display debug log messages')
    return parser


def partition_swan():
    """
    Partitions the output of the SWAN model into a smaller dataset.

    The output of swan can be large, in the order of GB. Partitioning it, and
    saving the smaller partitioned dataset into netCDF format can be useful as
    it allows the creation of smaller test cases.
    """
    main_logger = logging.getLogger()
    main_logger.handlers = []
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    main_logger.addHandler(handler)
    main_logger.setLevel(logging.INFO)

    parser = setup_arg_parser()
    parser.add_argument('--partition', action='store_true', default=False,
                        help='Partition the SWAN dataset according to the sizeaz and sizer parameters of the parameter file. If this flag is not set the entire SWAN dataset is read in memory and saved to disk as a netCDF file.')
    args = parser.parse_args()
    if args.params_file is None:
        main_logger.error('Please specify a parameter file')
        sys.exit(1)
    if args.debug is True:
        main_logger.setLevel(logging.DEBUG)

    file_param = args.params_file
    p = tools.load_python_file(file_param)

    # Read model Data and SWAN spectra

    try:
        run_scenario.run_partition_swan(p, args.partition)
    except KeyboardInterrupt:
        main_logger.error('\nInterrupted by user (Ctrl+C)')
        sys.exit(1)
    sys.exit(0)


def run_harmony_fwd():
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
        main_logger.error('Please specify a parameter file')
        sys.exit(1)
    if args.debug is True:
        main_logger.setLevel(logging.DEBUG)

    file_param = args.params_file
    p = tools.load_python_file(file_param)
    try:
        run_scenario.run_stereoid_fwd(p)  # , args.die_on_error)
    except KeyboardInterrupt:
        main_logger.error('\nInterrupted by user (Ctrl+C)')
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
        main_logger.error('Please specify a parameter file')
        sys.exit(1)
    if args.debug is True:
        main_logger.setLevel(logging.DEBUG)

    file_param = args.params_file
    p = tools.load_python_file(file_param)
    try:
        run_scenario.compute_lut(p)  # , args.die_on_error)
    except KeyboardInterrupt:
        main_logger.error('\nInterrupted by user (Ctrl+C)')
        sys.exit(1)
    sys.exit(0)
