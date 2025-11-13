            private int maxSearchDepth = 20; // Allow deep search, limited by time/complexity
            private float timePenaltyFactor = 0.98f; // Slight preference for longer wins (0.98^depth)

            public HybridChessAI(int contextWindow = 120, int maxDepth = 20)
            {
                brain = new TensorSequenceTree(contextWindow, 0.85f);
                random = new Random();
                exploitationPatterns = new Dictionary<string, OpponentExploitationPattern>();
                exploitationMemory = new List<GameExploitationData>();
                maxSearchDepth = maxDepth;
            }
