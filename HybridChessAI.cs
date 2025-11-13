using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ChessConradTree;
using TensorSequenceTree = ConradTree.TensorSequenceTree;

namespace ChessConradTreeGUI
{
    // Tensor-based chess AI that predicts moves from board states
    // Uses minimax only as fallback when predictions are unavailable
    public class HybridChessAI
    {
        private TensorSequenceTree brain;
        private Random random;
        private const int PREDICTION_CANDIDATES = 10;
        private const float CONFIDENCE_THRESHOLD = 0.3f; // Minimum confidence to use tensor prediction
        private const float FALLBACK_THRESHOLD = 0.15f; // Below this, use minimax

        private StockfishEngine stockfishEngine;

        // Store winning board state sequences for learning
        private List<List<Tensor>> winningSequences;
        private List<List<Tensor>> drawSequences;
        private const int MAX_SEQUENCES = 5000;