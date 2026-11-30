#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
#
# SPDX-License-Identifier: MIT OR CC-BY-4.0

"""
Script for tuning optimal parameters of orientation algorithms
on the BROAD dataset. For each trial and each parameter combination, the
orientation error (RMSE) is computed; a two-pass search is implemented: first over a coarse grid,
then refinement around the global minimum of the averaged error.
"""

import argparse
import itertools
import json
import multiprocessing
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import pyximport
import scipy.io as spio
import warnings

# Helper functions: acc+mag → quaternion conversion, quaternion multiplication,
# RMSE calculation, result loading, averaging over trial groups
from broad_utils import quatFromAccMag, quatmult, calculateRMSE, loadResults, getAveragedRmseValues

pyximport.install()
# The Madgwick/Mahony algorithms are implemented in C++ and built by pyximport
# (a C++ compiler is required in the system). The madgwick_mahony module provides classes
# MadgwickAHRS / MahonyAHRS with setState() and updateBatch() methods.
from madgwick_mahony import MadgwickAHRS, MahonyAHRS


def runMadgwick(data, beta):
    """Run the Madgwick filter over one trial with a given beta value.
    Returns an array of orientation quaternions (one per sample)."""
    acc = data['imu_acc']
    gyr = data['imu_gyr']
    mag = data['imu_mag']
    sampling_rate = data['sampling_rate']

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        obj = MadgwickAHRS(beta, sampling_rate)
    # The initial orientation is computed from the first accelerometer/magnetometer sample
    # so that the filter starts immediately with the correct orientation (without "run-in").
    obj.setState(quatFromAccMag(acc[0], mag[0]))
    quat = obj.updateBatch(gyr, acc, mag)   # Batch processing of the whole trial
    # Multiplication by a 90° rotation quaternion around the z-axis: transforms the coordinate system
    # so that the earth frame is ENU (east-north-up) — to match the dataset reference data.
    quat = quatmult(np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], float), quat)
    return quat


def runMahony(data, Kp, Ki):
    """Run the Mahony filter over one trial with given Kp and Ki.
    Returns an array of orientation quaternions."""
    acc = data['imu_acc']
    gyr = data['imu_gyr']
    mag = data['imu_mag']
    sampling_rate = data['sampling_rate']

    obj = MahonyAHRS(Kp, Ki, sampling_rate)
    obj.setState(quatFromAccMag(acc[0], mag[0]))   # Initialization from the first sample
    quat, _ = obj.updateBatch(gyr, acc, mag)       # The second value is the accumulated error integral
    quat = quatmult(np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], float), quat)  # ENU
    return quat


def _runGrid(data, fn, paramGrid):
    """One filter pass over all combinations in paramGrid.
    paramGrid: dict {parameter_name: value_array}.
    Returns a dict with ndarray fields RMSE (total, heading, inclination),
    whose dimensions correspond to the number of parameters (Cartesian product).
    """
    paramNames = list(paramGrid.keys())
    paramValues = list(paramGrid.values())
    shape = [len(p) for p in paramValues]
    out = dict(
        total_rmse_deg=np.zeros(shape),
        heading_rmse_deg=np.zeros(shape),
        inclination_rmse_deg=np.zeros(shape),
    )
    # itertools.product(enumerate(...)) yields index + value for each dimension
    for params in itertools.product(*[enumerate(p) for p in paramValues]):
        ind = tuple(c[0] for c in params)                       # index in the n-dimensional array
        p = dict(zip(paramNames, [c[1] for c in params]))       # the parameter values themselves
        imu_quat = fn(data, **p)                                # run the filter
        errors = calculateRMSE(imu_quat, data['opt_quat'], data['movement'])
        for k in out:
            out[k][ind] = errors[k]                             # write metrics to the corresponding cell
    return out


def _refineGrid(paramGrid, best_idx, refine_points=5, neighbor_span=1):
    """Build a fine grid around the best point.
    refine_points: int or dict; neighbor_span: int (1 = window ±1 coarse-grid node)."""
    fine = {}
    for dim, (name, values) in enumerate(paramGrid.items()):
        values = np.asarray(values, dtype=float)
        i = best_idx[dim]
        # Refinement window bounds: neighboring nodes along each axis (clipped at the edges)
        lo = values[max(i - neighbor_span, 0)]
        hi = values[min(i + neighbor_span, len(values) - 1)]
        P = refine_points[name] if isinstance(refine_points, dict) else refine_points
        if lo == hi:
            # The window degenerated (single value) — nothing to refine
            fine[name] = np.array([lo])
        else:
            fine[name] = np.linspace(lo, hi, P)     # uniform fine grid
    return fine


def _coarsenGrid(paramGrid, factor=5):
    """Grid thinning — take every factor-th element.
    factor: int or dict {param_name: int}."""
    out = {}
    for name, v in paramGrid.items():
        cf = factor[name] if isinstance(factor, dict) else factor
        out[name] = np.asarray(v, dtype=float)[::cf]
    return out


def gridProcess(trialName, dataPath, fn, paramGrid):
    """One grid pass for one trial (without refinement).
    Used as a task for multiprocessing.Pool."""
    data = spio.loadmat(dataPath / f'{trialName}.mat')
    # .mat arrays may be non-C-contiguous (transposed), and C++ code requires
    # contiguous memory — convert to C order.
    for k in ('imu_gyr', 'imu_acc', 'imu_mag'):
        data[k] = np.ascontiguousarray(data[k])
    # movement — mask "movement is present"; squeeze() removes extra axes, astype(bool) ensures type
    data['movement'] = data['movement'].squeeze().astype(bool)

    print('starting', 'x'.join(str(len(p)) for p in paramGrid.values()),
          'grid search for', trialName)
    sys.stdout.flush()
    return trialName, _runGrid(data, fn, paramGrid)



def run(dataPath, outPath, trials, name, fn, params, workerCount, force,
        refine=False, refine_points=5, coarse_factor=5):
    """Common wrapper for running parameter tuning.
    name — algorithm name (used in the filename);
    fn — filtering function (runMadgwick/runMahony);
    refine — whether to enable two-pass search (coarse grid + refinement).
    
    if refine = true
    for the initial guess, the following parameters can be chosen:
    coarse_factor = sqrt(N/2), where N is the number of elements in the grid
    refine_points = 2*coarse_factor + 1
    """
    outFilename = outPath / f'results_{name}.mat'
    if not force and outFilename.exists():
        print(f'skipping grid search for {name} (use -f to overwrite)')
        return

    def _pass(paramGrid):
        """One pass over all trials in parallel.
        Returns dict: {metric: {'trial_<name>': ndarray with results over the grid}}."""
        workerFn = partial(gridProcess, dataPath=dataPath, fn=fn, paramGrid=paramGrid)
        results = dict(total_rmse_deg={}, heading_rmse_deg={}, inclination_rmse_deg={})
        # nullcontext() gives an "empty" context — allows uniform
        # use of `with` for both the pool and sequential execution.
        with multiprocessing.Pool(workerCount) if workerCount != 1 else nullcontext() as pool:
            if workerCount == 1:
                it = map(workerFn, trials.keys())
            else:
                it = pool.imap_unordered(workerFn, trials.keys(), chunksize=1)
            for i, (trialName, result) in enumerate(it, start=1):
                print(f'done: {i} of {len(trials)}')
                for k in results:
                    # MATLAB does not allow field names longer than 63 characters
                    assert len('trial_' + trialName) <= 63
                    results[k]['trial_' + trialName] = result[k]
        return results

    startTime = time.time()

    if refine:
        # ---- pass 1: coarse grid (thinning the original) ----
        coarseGrid = _coarsenGrid(params, factor=coarse_factor)
        n_coarse = int(np.prod([len(v) for v in coarseGrid.values()]))
        print(f'{name}: coarse pass, {n_coarse} points/trial')
        coarse = _pass(coarseGrid)

        # ---- global minimum over trial-averaged RMSE ----
        mean_rmse = np.mean(
            [coarse['total_rmse_deg']['trial_' + t] for t in trials], axis=0)
        best_idx = np.unravel_index(np.argmin(mean_rmse), mean_rmse.shape)
        best_params = {k: np.asarray(coarseGrid[k])[i]
                       for k, i in zip(coarseGrid.keys(), best_idx)}
        print(f'{name}: coarse best = {best_params} '
              f'(mean RMSE {mean_rmse[best_idx]:.4f})')

        # ---- pass 2: fine grid around the found minimum ----
        finalGrid = _refineGrid(coarseGrid, best_idx, refine_points)
        n_fine = int(np.prod([len(v) for v in finalGrid.values()]))
        print(f'{name}: fine pass, {n_fine} points/trial')
        results = _pass(finalGrid)
    else:
        finalGrid = params
        results = _pass(params)

    duration = time.time() - startTime
    n_points = int(np.prod([len(v) for v in finalGrid.values()]))
    print(f'{name}: {n_points} params × {len(trials)} trials in {duration:.0f}s, '
          f'{1000 * duration / n_points:.0f} ms/val')

    # Saving results to .mat (long field names, compression, column vectors)
    results['param_names'] = np.array(list(finalGrid.keys()), object)
    results['param_values'] = finalGrid
    spio.savemat(outFilename, results, long_field_names=True,
                 do_compression=True, oned_as='column')
    print(f'full results written to {outFilename}')


def createAverageRmseJson(outPath, trialInfo, name):
    """Writes averaged RMSE values for each trial and each group of trials to a json file.
    Reads the results and writes averaged RMSE by trials and by groups to JSON."""
    results = loadResults(outPath / f'results_{name}.mat')
    outFilename = outPath / f'results_{name}_average_rmse.json'
    avgRmse = getAveragedRmseValues(trialInfo, results)
    with open(outFilename, 'w') as f:
        json.dump(avgRmse, f, indent=2)
    print(f'averaged RMSE values written to {outFilename}')


def main():
    parser = argparse.ArgumentParser(description='Runs orientation estimation algorithms on the BROAD dataset with '
                                                 'linearly spaced parameters.')
    parser.add_argument('-f', '--force', action='store_true', help='overwrite existing files')
    parser.add_argument('-j', '--jobs', type=int, default=multiprocessing.cpu_count(),
                        metavar='N',
                        help='number of worker processes to use, default: %(default)s (cpu count)')
    args = parser.parse_args()

    basePath = Path(__file__).resolve().parent
    dataPath = basePath / '..' / 'data_mat'        # Path to .mat data
    outPath = basePath / 'out_deepseek'            # Directory for results
    outPath.mkdir(exist_ok=True)

    with open(dataPath / 'trials.json') as f:
        trialInfo = json.load(f)                   # Description of trials and groups

    # --- Madgwick: single parameter beta ---
    madgwickParams = {
        'beta': np.round(np.arange(0.01, 0.300001, 0.01), 8),
    }
    run(dataPath, outPath, trialInfo['trials'], 'madgwick', runMadgwick, madgwickParams,
        args.jobs, args.force, refine=True, refine_points=9, coarse_factor=4)
    createAverageRmseJson(outPath, trialInfo, 'madgwick')

    # --- Mahony: two parameters Kp and Ki (2D grid) ---
    mahonyParams = {
        'Kp': np.round(np.arange(0.02, 2.00, 0.02), 8),
        'Ki': np.round(np.arange(0.0, 0.0040, 0.0001), 8),
    }
    run(dataPath, outPath, trialInfo['trials'], 'mahony', runMahony, mahonyParams,
        args.jobs, args.force, refine=True, refine_points={'Kp':17, 'Ki':11}, coarse_factor={'Kp':8, 'Ki':5})
    createAverageRmseJson(outPath, trialInfo, 'mahony')


if __name__ == '__main__':
    main()