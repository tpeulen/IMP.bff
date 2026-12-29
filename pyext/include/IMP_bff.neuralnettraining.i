/*
 * Training a dense network: the options, the result with its loss curves,
 * and the two entry points. The msgpack document train_neural_net returns is the
 * one IMP.bff.NeuralNet evaluates (IMP_bff.core.i).
 */
%{
#include <IMP/bff/learn/NeuralNetTraining.h>
%}

IMP_SWIG_VALUE(IMP::bff, NeuralNetTrainOptions, NeuralNetTrainOptionsList);
IMP_SWIG_VALUE(IMP::bff, NeuralNetTraining, NeuralNetTrainings);
/* Assignable from a Python list: without this SWIG's setter wants a
   VectorInt proxy. */
%naturalvar IMP::bff::NeuralNetTrainOptions::hidden_layer_sizes;
%naturalvar IMP::bff::NeuralNetTrainOptions::activation;

%include "IMP/bff/learn/NeuralNetTraining.h"

%pythoncode %{
def train_neural_net_arrays(X, Y, options=None):
    """Fit a neural network to arrays.

    The same as `train_neural_net`, with the shapes read from the arrays.

    :param X: inputs, shape (samples, features)
    :param Y: targets, shape (samples, targets) or (samples,) for one target
    :param options: a `NeuralNetTrainOptions`; None takes the defaults
    :return: a `NeuralNetTraining`; its `get_network()` is the network as a
        `bff.neural_net` msgpack document (`bytes`)
    """
    import numpy as np
    X = np.ascontiguousarray(X, dtype=float)
    Y = np.ascontiguousarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("X must be (n, n_features) and Y (n,) or (n, n_targets)")
    if options is None:
        options = NeuralNetTrainOptions()
    return train_neural_net_with_history(
        X.ravel().tolist(), X.shape[0], X.shape[1],
        Y.ravel().tolist(), Y.shape[1], options)
%}
