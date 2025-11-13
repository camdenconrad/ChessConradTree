using System;
using System.Collections.Generic;
using System.Linq;

namespace ChessConradTreeGUI
{
    public partial class ChessBoard
    {
        /// <summary>
        /// Create a deep copy of the chess board for Minimax exploration
        /// </summary>
        public ChessBoard Clone()
        {
            var cloned = new ChessBoard();

            // Copy board state
            for (int rank = 0; rank < 8; rank++)
            {
                for (int file = 0; file < 8; file++)
                {
                    cloned.SetPieceAt(rank, file, this.GetPieceAt(rank, file));
                }
            }

            // Copy move history
            cloned.moveHistory = new List<string>(this.moveHistory);
            cloned.WhiteToMove = this.WhiteToMove;

            return cloned;
        }

        /// <summary>
        /// Set piece at position (needed for cloning)
        /// </summary>
        public void SetPieceAt(int rank, int file, string piece)
        {
            // Implementation depends on your internal board representation
            // This is a placeholder - adjust based on your actual ChessBoard implementation
        }
    }
}
