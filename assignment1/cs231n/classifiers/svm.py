from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange

def svm_loss_vectorized(W, X, y, reg):
    """
    SVM loss function, vectorized version.

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """

    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)


    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the SVM loss, storing the               #
    # result in loss.                                                           #
    #############################################################################
    num_classes = W.shape[1]
    num_train = X.shape[0]

    scores = X @ W
    scores_y = scores[np.arange(num_train), y].reshpe(-1,1)
    margins = np.maximum(0, scores - scores_y + 1)
    margins[np.arange(num_train), y] = 0
    loss = np.sum(margins) / num_train + reg * np.sum(W * W)

    dS = (margins > 0).astype(int)
    dS[np.arange(num_train), y] -= np.sum(dS, axis=1)
    dW = X.T @ dS / num_train + 2 * reg * W
    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the gradient for the SVM                #
    # loss, storing the result in dW.                                           #
    #                                                                           #
    # Hint: Instead of computing the gradient from scratch, it may be easier    #
    # to reuse some of the intermediate values that you used to compute the     #
    # loss.                                                                     #
    #############################################################################

    return loss, dW