
using RepliKate;

namespace ChessConradTree;

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

public class TensorNode
{
    public Tensor Value { get; private set; }
    private List<Tensor> nextTensors; // Store all observed next tensors
    private List<float> nextWeights; // Weights/frequencies for each next tensor
    private float totalWeight;

    public TensorNode(Tensor value)
    {
        Value = value.Clone();
        nextTensors = new List<Tensor>();
        nextWeights = new List<float>();
        totalWeight = 0;
    }

    // Record what comes after this node in a sequence
    public void RecordNext(Tensor nextTensor, float weight = 1.0f)
    {
        // Check if we already have a very similar tensor
        int existingIndex = FindSimilarTensor(nextTensor, 0.95f); // 95% similarity threshold

        if (existingIndex >= 0)
        {
            // Update existing tensor with weighted average
            nextWeights[existingIndex] += weight;
            float alpha = weight / nextWeights[existingIndex];

            for (int i = 0; i < nextTensors[existingIndex].Size; i++)
            {
                nextTensors[existingIndex].Data[i] =
                    alpha * nextTensor.Data[i] + (1 - alpha) * nextTensors[existingIndex].Data[i];
            }
        }
        else
        {
            // Add new tensor
            nextTensors.Add(nextTensor.Clone());
            nextWeights.Add(weight);
        }

        totalWeight += weight;
    }

    // Find index of similar tensor, or -1 if not found
    private int FindSimilarTensor(Tensor query, float threshold)
    {
        for (int i = 0; i < nextTensors.Count; i++)
        {
            if (CosineSimilarity(query, nextTensors[i]) >= threshold)
                return i;
        }
        return -1;
    }

    // Get the most likely next tensor
    public Tensor GetMostLikelyNext()
    {
        if (nextTensors.Count == 0) return null;

        int bestIndex = 0;
        float bestWeight = nextWeights[0];

        for (int i = 1; i < nextWeights.Count; i++)
        {
            if (nextWeights[i] > bestWeight)
            {
                bestWeight = nextWeights[i];
                bestIndex = i;
            }
        }

        return nextTensors[bestIndex].Clone();
    }

    // Get all possible next tensors with their probabilities
    public List<(Tensor tensor, float probability)> GetNextProbabilities()
    {
        if (totalWeight == 0) return new List<(Tensor, float)>();

        var result = new List<(Tensor, float)>();
        for (int i = 0; i < nextTensors.Count; i++)
        {
            result.Add((nextTensors[i].Clone(), nextWeights[i] / totalWeight));
        }

        return result.OrderByDescending(x => x.Item2).ToList();
    }

    // Get top N predictions with scores
    public List<(Tensor tensor, float score)> GetTopNext(int count = 5)
    {
        if (nextTensors.Count == 0) return new List<(Tensor, float)>();
        if (totalWeight == 0) return new List<(Tensor, float)>();

        var scored = new List<(Tensor, float)>();
        for (int i = 0; i < nextTensors.Count; i++)
        {
            scored.Add((nextTensors[i].Clone(), nextWeights[i] / totalWeight));
        }

        return scored
            .OrderByDescending(x => x.Item2)
            .Take(count)
            .ToList();
    }

    // Find most similar next tensor by similarity
    public Tensor GetMostSimilarNext(Tensor queryTensor)
    {
        if (nextTensors.Count == 0) return null;

        int bestIndex = 0;
        float bestSimilarity = CosineSimilarity(queryTensor, nextTensors[0]);

        for (int i = 1; i < nextTensors.Count; i++)
        {
            float similarity = CosineSimilarity(queryTensor, nextTensors[i]);
            if (similarity > bestSimilarity)
            {
                bestSimilarity = similarity;
                bestIndex = i;
            }
        }

        return nextTensors[bestIndex].Clone();
    }

    // Get weighted blend of top predictions
    public Tensor GetBlendedPrediction(int topK = 3)
    {
        if (nextTensors.Count == 0) return null;
        if (totalWeight == 0) return null;

        var topPredictions = GetTopNext(topK);
        if (topPredictions.Count == 0) return null;

        // Create weighted average of top predictions
        Tensor result = new Tensor(nextTensors[0].Shape);
        float sumWeights = topPredictions.Sum(p => p.score);

        foreach (var (tensor, score) in topPredictions)
        {
            float weight = score / sumWeights;
            for (int i = 0; i < result.Size; i++)
            {
                result.Data[i] += tensor.Data[i] * weight;
            }
        }

        return result;
    }

    private float CosineSimilarity(Tensor a, Tensor b)
    {
        if (a.Size != b.Size) return 0;

        float dot = 0;
        float magA = 0;
        float magB = 0;

        for (int i = 0; i < a.Size; i++)
        {
            dot += a.Data[i] * b.Data[i];
            magA += a.Data[i] * a.Data[i];
            magB += b.Data[i] * b.Data[i];
        }

        magA = (float)Math.Sqrt(magA);
        magB = (float)Math.Sqrt(magB);

        if (magA < 1e-8f || magB < 1e-8f) return 0;

        return dot / (magA * magB);
    }

    // Serialize node to dictionary for JSON/file storage
    public Dictionary<string, object> Serialize()
    {
        return new Dictionary<string, object>
        {
            { "value", Value.Serialize() },
            { "nextTensors", nextTensors.Select(t => t.Serialize()).ToList() },
            { "nextWeights", nextWeights },
            { "totalWeight", totalWeight }
        };
    }

    // Deserialize node from dictionary
    public static TensorNode Deserialize(Dictionary<string, object> data)
    {
        var valueData = (Dictionary<string, object>)data["value"];
        Tensor value = Tensor.Deserialize(valueData);
        
        TensorNode node = new TensorNode(value);
        
        var nextTensorsData = (List<object>)data["nextTensors"];
        node.nextTensors = nextTensorsData
            .Cast<Dictionary<string, object>>()
            .Select(t => Tensor.Deserialize(t))
            .ToList();
        
        node.nextWeights = ((List<object>)data["nextWeights"])
            .Cast<float>()
            .ToList();
        
        node.totalWeight = Convert.ToSingle(data["totalWeight"]);
        
        return node;
    }
}

public class TensorSequenceTree
{
    private List<TensorNode> nodes; // All unique tensor nodes
    private List<Tensor> fullSequence; // Complete training sequence

    // Dynamic n-gram models for tensors
    private Dictionary<int, List<(List<Tensor> context, Dictionary<int, float> nextIndices)>> nGrams;

    private int maxContextWindow;
    private int tensorSize;
    private float similarityThreshold; // For clustering similar tensors

    public TensorSequenceTree(int maxContextWindow = 120, float similarityThreshold = 0.95f)
    {
        nodes = new List<TensorNode>();
        fullSequence = new List<Tensor>();
        nGrams = new Dictionary<int, List<(List<Tensor>, Dictionary<int, float>)>>();

        this.maxContextWindow = Math.Max(2, Math.Min(maxContextWindow, 20));
        this.similarityThreshold = similarityThreshold;
        tensorSize = 0;

        // Initialize n-gram dictionaries
        for (int n = 2; n <= this.maxContextWindow; n++)
        {
            nGrams[n] = new List<(List<Tensor>, Dictionary<int, float>)>();
        }
    }

    public int GetMaxContextWindow() => maxContextWindow;
    public int GetTensorSize() => tensorSize;

    // Learn from a sequence of tensors (e.g., player movement vectors)
    public void Learn(Tensor[] sequence)
    {
        if (sequence == null || sequence.Length == 0) return;

        // Set tensor size from first tensor
        if (tensorSize == 0 && sequence.Length > 0)
        {
            tensorSize = sequence[0].Size;
        }

        // Validate all tensors have same size
        foreach (var tensor in sequence)
        {
            if (tensor.Size != tensorSize)
                throw new ArgumentException($"All tensors must have size {tensorSize}");
        }

        fullSequence.AddRange(sequence.Select(t => t.Clone()));

        // Build transition graph
        for (int i = 0; i < sequence.Length - 1; i++)
        {
            Tensor current = sequence[i];
            Tensor next = sequence[i + 1];

            // Find or create node for current tensor
            int nodeIndex = FindOrCreateNode(current);
            nodes[nodeIndex].RecordNext(next);
        }

        // Ensure last tensor has a node
        FindOrCreateNode(sequence[sequence.Length - 1]);

        // Build n-gram models
        BuildNGrams(sequence);
    }

    // Find existing node or create new one
    private int FindOrCreateNode(Tensor tensor)
    {
        // Try to find similar existing node
        for (int i = 0; i < nodes.Count; i++)
        {
            if (CosineSimilarity(tensor, nodes[i].Value) >= similarityThreshold)
            {
                // Update node value with moving average
                float alpha = 0.2f;
                for (int j = 0; j < tensor.Size; j++)
                {
                    nodes[i].Value.Data[j] = alpha * tensor.Data[j] + (1 - alpha) * nodes[i].Value.Data[j];
                }
                return i;
            }
        }

        // Create new node
        nodes.Add(new TensorNode(tensor));
        return nodes.Count - 1;
    }

    private void BuildNGrams(Tensor[] sequence)
    {
        // Build n-grams for all sizes from 2 to maxContextWindow
        for (int n = 2; n <= maxContextWindow; n++)
        {
            if (sequence.Length < n)
                continue;

            for (int i = 0; i <= sequence.Length - n; i++)
            {
                // Build context from n-1 tensors
                List<Tensor> context = new List<Tensor>();
                for (int j = 0; j < n - 1; j++)
                {
                    context.Add(sequence[i + j].Clone());
                }

                int nextIndex = i + n - 1;
                AddNGram(n, context, nextIndex);
            }
        }
    }

    private void AddNGram(int n, List<Tensor> context, int nextIndex)
    {
        // Try to find existing matching context
        bool found = false;
        foreach (var entry in nGrams[n])
        {
            if (ContextMatches(entry.context, context))
            {
                // Update next index weight
                if (!entry.nextIndices.ContainsKey(nextIndex))
                    entry.nextIndices[nextIndex] = 0;
                entry.nextIndices[nextIndex]++;
                found = true;
                break;
            }
        }

        if (!found)
        {
            // Create new n-gram entry
            var newEntry = (new List<Tensor>(context.Select(t => t.Clone())), new Dictionary<int, float> { { nextIndex, 1.0f } });
            nGrams[n].Add(newEntry);
        }
    }

    private bool ContextMatches(List<Tensor> context1, List<Tensor> context2)
    {
        if (context1.Count != context2.Count) return false;

        for (int i = 0; i < context1.Count; i++)
        {
            if (CosineSimilarity(context1[i], context2[i]) < similarityThreshold)
                return false;
        }

        return true;
    }

    // Predict the next N tensors based on current context
    public Tensor[] PredictNext(Tensor[] context, int count = 1, bool useBlending = false)
    {
        if (context == null || context.Length == 0)
            return new Tensor[0];

        List<Tensor> predictions = new List<Tensor>();
        List<Tensor> currentContext = new List<Tensor>(context.Select(t => t.Clone()));

        for (int i = 0; i < count; i++)
        {
            Tensor next = PredictSingleNext(currentContext.ToArray(), useBlending);

            if (next == null) break;

            predictions.Add(next);
            currentContext.Add(next);

            // Keep context window reasonable
            if (currentContext.Count > maxContextWindow)
            {
                currentContext.RemoveAt(0);
            }
        }

        return predictions.ToArray();
    }

    // Get top N predictions with confidence scores
    public List<(Tensor tensor, float confidence)> GetTopPredictions(Tensor[] context, int topN = 5)
    {
        if (context == null || context.Length == 0)
            return new List<(Tensor, float)>();

        var candidates = new Dictionary<int, float>(); // Index -> score

        // Try n-grams from longest to shortest
        for (int n = maxContextWindow; n >= 2; n--)
        {
            if (nGrams.ContainsKey(n) && context.Length >= n - 1)
            {
                float weight = (float)n; // Weight increases with context size
                TryAddPredictions(candidates, context, n, weight);
            }
        }

        // Add unigram predictions (from last tensor's node)
        if (context.Length > 0)
        {
            Tensor lastTensor = context[context.Length - 1];
            int nodeIndex = FindSimilarNode(lastTensor);

            if (nodeIndex >= 0)
            {
                var topNext = nodes[nodeIndex].GetTopNext(topN);
                foreach (var (tensor, score) in topNext)
                {
                    // Find this tensor in fullSequence to get its index
                    int index = FindTensorIndex(tensor);
                    if (index >= 0)
                    {
                        if (!candidates.ContainsKey(index))
                            candidates[index] = 0;
                        candidates[index] += score * 1.0f;
                    }
                }
            }
        }

        // Normalize and return top N
        float total = candidates.Values.Sum();
        if (total == 0) return new List<(Tensor, float)>();

        return candidates
            .OrderByDescending(kvp => kvp.Value)
            .Take(topN)
            .Select(kvp => (fullSequence[kvp.Key].Clone(), kvp.Value / total))
            .ToList();
    }

    private void TryAddPredictions(Dictionary<int, float> candidates, Tensor[] context, int n, float weight)
    {
        int contextSize = n - 1;
        if (context.Length < contextSize) return;

        // Get context window
        List<Tensor> contextWindow = context
            .Skip(context.Length - contextSize)
            .Take(contextSize)
            .ToList();

        // Find matching n-gram
        foreach (var entry in nGrams[n])
        {
            if (ContextMatches(entry.context, contextWindow))
            {
                float total = entry.nextIndices.Values.Sum();
                foreach (var kvp in entry.nextIndices)
                {
                    if (!candidates.ContainsKey(kvp.Key))
                        candidates[kvp.Key] = 0;

                    float probability = kvp.Value / total;
                    candidates[kvp.Key] += probability * weight;
                }
                break; // Found matching context
            }
        }
    }

    private Tensor PredictSingleNext(Tensor[] context, bool useBlending)
    {
        var topPredictions = GetTopPredictions(context, useBlending ? 3 : 1);

        if (topPredictions.Count == 0)
            return null;

        if (!useBlending)
            return topPredictions[0].tensor;

        // Blend top predictions
        Tensor result = new Tensor(tensorSize);
        float totalConfidence = topPredictions.Sum(p => p.confidence);

        foreach (var (tensor, confidence) in topPredictions)
        {
            float weight = confidence / totalConfidence;
            for (int i = 0; i < result.Size; i++)
            {
                result.Data[i] += tensor.Data[i] * weight;
            }
        }

        return result;
    }

    private int FindSimilarNode(Tensor tensor)
    {
        for (int i = 0; i < nodes.Count; i++)
        {
            if (CosineSimilarity(tensor, nodes[i].Value) >= similarityThreshold)
                return i;
        }
        return -1;
    }

    private int FindTensorIndex(Tensor tensor)
    {
        for (int i = 0; i < fullSequence.Count; i++)
        {
            if (CosineSimilarity(tensor, fullSequence[i]) >= 0.99f)
                return i;
        }
        return -1;
    }

    // Continue the sequence based on learned patterns
    public Tensor[] ContinueSequence(int count = 10, bool useBlending = false)
    {
        if (fullSequence.Count == 0)
            return new Tensor[0];

        // Use the last few tensors as context
        int contextSize = Math.Min(maxContextWindow - 1, fullSequence.Count);
        Tensor[] context = fullSequence
            .Skip(fullSequence.Count - contextSize)
            .Take(contextSize)
            .ToArray();

        return PredictNext(context, count, useBlending);
    }

    // Get similar tensors from learned data
    public List<(Tensor tensor, float similarity)> GetSimilarTensors(Tensor queryTensor, int topN = 5)
    {
        var similarities = new List<(Tensor, float)>();

        foreach (var tensor in fullSequence)
        {
            float similarity = CosineSimilarity(queryTensor, tensor);
            similarities.Add((tensor.Clone(), similarity));
        }

        return similarities
            .OrderByDescending(s => s.Item2)
            .Take(topN)
            .ToList();
    }

    // Interpolate between two tensors in the learned space
    public Tensor Interpolate(Tensor from, Tensor to, float t)
    {
        if (from.Size != to.Size)
            throw new ArgumentException("Tensors must have same size");

        Tensor result = new Tensor(from.Size);
        for (int i = 0; i < from.Size; i++)
        {
            result.Data[i] = from.Data[i] * (1 - t) + to.Data[i] * t;
        }

        return result;
    }

    // Get statistics
    public string GetStatistics()
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"Learned sequence length: {fullSequence.Count} tensors");
        sb.AppendLine($"Unique tensor nodes: {nodes.Count}");
        sb.AppendLine($"Tensor size: {tensorSize}");
        sb.AppendLine($"Max context window: {maxContextWindow}");
        sb.AppendLine($"Similarity threshold: {similarityThreshold:F3}");

        for (int n = 2; n <= maxContextWindow; n++)
        {
            if (nGrams.ContainsKey(n))
            {
                string gramName = n == 2 ? "Bigrams" :
                                  n == 3 ? "Trigrams" :
                                  $"{n}-grams";
                sb.AppendLine($"{gramName}: {nGrams[n].Count}");
            }
        }

        // Calculate average transitions per node
        if (nodes.Count > 0)
        {
            float avgTransitions = (float)nodes.Average(n => n.GetNextProbabilities().Count);
            sb.AppendLine($"Average transitions per node: {avgTransitions:F2}");
        }

        return sb.ToString();
    }

    private float CosineSimilarity(Tensor a, Tensor b)
    {
        if (a.Size != b.Size) return 0;

        float dot = 0;
        float magA = 0;
        float magB = 0;

        for (int i = 0; i < a.Size; i++)
        {
            dot += a.Data[i] * b.Data[i];
            magA += a.Data[i] * a.Data[i];
            magB += b.Data[i] * b.Data[i];
        }

        magA = (float)Math.Sqrt(magA);
        magB = (float)Math.Sqrt(magB);

        if (magA < 1e-8f || magB < 1e-8f) return 0;

        return dot / (magA * magB);
    }

    // Clear all learned data
    public void Clear()
    {
        nodes.Clear();
        fullSequence.Clear();
        foreach (var dict in nGrams.Values)
        {
            dict.Clear();
        }
        tensorSize = 0;
    }

    // Save model to file
    public void SaveToFile(string filePath)
    {
        try
        {
            var data = new Dictionary<string, object>
            {
                { "maxContextWindow", maxContextWindow },
                { "tensorSize", tensorSize },
                { "similarityThreshold", similarityThreshold },
                { "nodes", nodes.Select(n => n.Serialize()).ToList() },
                { "fullSequence", fullSequence.Select(t => t.Serialize()).ToList() },
                { "nGrams", SerializeNGrams() }
            };

            string json = System.Text.Json.JsonSerializer.Serialize(data, new System.Text.Json.JsonSerializerOptions 
            { 
                WriteIndented = true 
            });
            
            System.IO.File.WriteAllText(filePath, json);
            Console.WriteLine($"Model saved to {filePath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error saving model: {ex.Message}");
            throw;
        }
    }

    // Load model from file
    public static TensorSequenceTree LoadFromFile(string filePath)
    {
        try
        {
            string json = System.IO.File.ReadAllText(filePath);
            var data = System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, object>>(json);

            if (data == null)
                throw new InvalidOperationException("Failed to deserialize model data");

            int maxContextWindow = Convert.ToInt32(data["maxContextWindow"]);
            float similarityThreshold = Convert.ToSingle(data["similarityThreshold"]);

            TensorSequenceTree tree = new TensorSequenceTree(maxContextWindow, similarityThreshold);

            tree.tensorSize = Convert.ToInt32(data["tensorSize"]);

            // Deserialize nodes
            var nodesData = (List<object>)data["nodes"];
            tree.nodes = nodesData
                .Cast<Dictionary<string, object>>()
                .Select(n => TensorNode.Deserialize(n))
                .ToList();

            // Deserialize full sequence
            var sequenceData = (List<object>)data["fullSequence"];
            tree.fullSequence = sequenceData
                .Cast<Dictionary<string, object>>()
                .Select(t => Tensor.Deserialize(t))
                .ToList();

            // Deserialize n-grams
            tree.DeserializeNGrams((Dictionary<string, object>)data["nGrams"]);

            Console.WriteLine($"Model loaded from {filePath}");
            return tree;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error loading model: {ex.Message}");
            throw;
        }
    }

    private Dictionary<string, object> SerializeNGrams()
    {
        var result = new Dictionary<string, object>();

        foreach (var kvp in nGrams)
        {
            int n = kvp.Key;
            var entries = kvp.Value;

            var serializedEntries = entries.Select(entry => new Dictionary<string, object>
            {
                { "context", entry.context.Select(t => t.Serialize()).ToList() },
                { "nextIndices", entry.nextIndices }
            }).ToList();

            result[n.ToString()] = serializedEntries;
        }

        return result;
    }

    private void DeserializeNGrams(Dictionary<string, object> nGramsData)
    {
        foreach (var kvp in nGramsData)
        {
            if (int.TryParse(kvp.Key, out int n))
            {
                var entries = (List<object>)kvp.Value;
                nGrams[n] = new List<(List<Tensor>, Dictionary<int, float>)>();

                foreach (var entryObj in entries)
                {
                    var entry = (Dictionary<string, object>)entryObj;
                    
                    var contextData = (List<object>)entry["context"];
                    var context = contextData
                        .Cast<Dictionary<string, object>>()
                        .Select(t => Tensor.Deserialize(t))
                        .ToList();

                    var nextIndicesObj = (Dictionary<string, object>)entry["nextIndices"];
                    var nextIndices = nextIndicesObj
                        .ToDictionary(
                            kvp2 => int.Parse(kvp2.Key),
                            kvp2 => Convert.ToSingle(kvp2.Value)
                        );

                    nGrams[n].Add((context, nextIndices));
                }
            }
        }
    }
}
