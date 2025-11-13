
using ChessConradTree;

namespace ConradTree;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;

public class TensorNode
{
    public Tensor Value { get; private set; }
    private List<Tensor> nextTensors;
    private List<float> nextWeights;
    private float totalWeight;

    public TensorNode(Tensor value)
    {
        Value = value.Clone();
        nextTensors = new List<Tensor>();
        nextWeights = new List<float>();
        totalWeight = 0;
    }



    public void RecordNext(Tensor nextTensor, float weight = 1.0f)
    {
        int existingIndex = FindSimilarTensor(nextTensor, 0.95f);

        if (existingIndex >= 0)
        {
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
            nextTensors.Add(nextTensor.Clone());
            nextWeights.Add(weight);
        }

        totalWeight += weight;
    }

    private int FindSimilarTensor(Tensor query, float threshold)
    {
        for (int i = 0; i < nextTensors.Count; i++)
        {
            if (CosineSimilarity(query, nextTensors[i]) >= threshold)
                return i;
        }
        return -1;
    }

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

    public Tensor GetBlendedPrediction(int topK = 3)
    {
        if (nextTensors.Count == 0) return null;
        if (totalWeight == 0) return null;

        var topPredictions = GetTopNext(topK);
        if (topPredictions.Count == 0) return null;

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
}

public class TensorSequenceTree
{
    private List<TensorNode> nodes;
    private List<Tensor> fullSequence;
    private Dictionary<int, List<(List<Tensor> context, Dictionary<int, float> nextIndices)>> nGrams;
    private int maxContextWindow;
    private int tensorSize;
    private float similarityThreshold;

    public TensorSequenceTree(int maxContextWindow = 8, float similarityThreshold = 0.95f)
    {
        nodes = new List<TensorNode>();
        fullSequence = new List<Tensor>();
        nGrams = new Dictionary<int, List<(List<Tensor>, Dictionary<int, float>)>>();

        this.maxContextWindow = Math.Max(2, Math.Min(maxContextWindow, 20));
        this.similarityThreshold = similarityThreshold;
        tensorSize = 0;

        for (int n = 2; n <= this.maxContextWindow; n++)
        {
            nGrams[n] = new List<(List<Tensor>, Dictionary<int, float>)>();
        }
    }

    public void SaveToFile(string filePath)
    {
        try
        {
            using (StreamWriter writer = new StreamWriter(filePath))
            {
                // Save context window and threshold
                writer.WriteLine($"CONTEXT_WINDOW:{maxContextWindow}");
                writer.WriteLine($"THRESHOLD:{similarityThreshold}");
                writer.WriteLine($"TENSOR_SIZE:{tensorSize}");
                writer.WriteLine($"TENSOR_COUNT:{fullSequence.Count}");

                // Save each tensor in the sequence
                foreach (var tensor in fullSequence)
                {
                    writer.WriteLine($"TENSOR_START");
                    writer.WriteLine($"SIZE:{tensor.Size}");
                    writer.WriteLine($"SHAPE:{string.Join(",", tensor.Shape)}");
                    writer.WriteLine($"DATA:{string.Join(",", tensor.Data.Select(d => d.ToString("F6")))}");
                    writer.WriteLine($"TENSOR_END");
                }
            }
        }
        catch (Exception ex)
        {
            throw new Exception($"Failed to save TensorSequenceTree to {filePath}: {ex.Message}");
        }
    }

    public static TensorSequenceTree LoadFromFile(string filePath)
    {
        try
        {
            using (StreamReader reader = new StreamReader(filePath))
            {
                int contextWindow = 120;
                float threshold = 0.85f;
                int tensorSize = 0;

                // Read header
                string line = reader.ReadLine();
                if (line != null && line.StartsWith("CONTEXT_WINDOW:"))
                    contextWindow = int.Parse(line.Split(':')[1]);

                line = reader.ReadLine();
                if (line != null && line.StartsWith("THRESHOLD:"))
                    threshold = float.Parse(line.Split(':')[1]);

                line = reader.ReadLine();
                if (line != null && line.StartsWith("TENSOR_SIZE:"))
                    tensorSize = int.Parse(line.Split(':')[1]);

                line = reader.ReadLine();
                int tensorCount = 0;
                if (line != null && line.StartsWith("TENSOR_COUNT:"))
                    tensorCount = int.Parse(line.Split(':')[1]);

                TensorSequenceTree tree = new TensorSequenceTree(contextWindow, threshold);
                tree.tensorSize = tensorSize;

                // Read tensors
                while ((line = reader.ReadLine()) != null)
                {
                    if (line == "TENSOR_START")
                    {
                        int size = 0;
                        int[] shape = null;
                        float[] data = null;

                        // Read tensor metadata
                        while ((line = reader.ReadLine()) != null && line != "TENSOR_END")
                        {
                            if (line.StartsWith("SIZE:"))
                            {
                                size = int.Parse(line.Split(':')[1]);
                            }
                            else if (line.StartsWith("SHAPE:"))
                            {
                                string shapeStr = line.Substring(6);
                                shape = shapeStr.Split(',').Select(int.Parse).ToArray();
                            }
                            else if (line.StartsWith("DATA:"))
                            {
                                string dataStr = line.Substring(5);
                                data = dataStr.Split(',').Select(float.Parse).ToArray();
                            }
                        }

                        // Reconstruct tensor with proper shape
                        if (shape != null && data != null && data.Length == size)
                        {
                            Tensor tensor = new Tensor(shape);
                            Array.Copy(data, tensor.Data, Math.Min(data.Length, tensor.Data.Length));
                            tree.fullSequence.Add(tensor);
                        }
                    }
                }

                return tree;
            }
        }
        catch (Exception ex)
        {
            throw new Exception($"Failed to load TensorSequenceTree from {filePath}: {ex.Message}");
        }
    }

    public int GetMaxContextWindow() => maxContextWindow;
    public int GetTensorSize() => tensorSize;

    public void Learn(Tensor[] sequence)
    {
        if (sequence == null || sequence.Length == 0) return;

        if (tensorSize == 0 && sequence.Length > 0)
        {
            tensorSize = sequence[0].Size;
        }

        foreach (var tensor in sequence)
        {
            if (tensor.Size != tensorSize)
                throw new ArgumentException($"All tensors must have size {tensorSize}");
        }

        fullSequence.AddRange(sequence.Select(t => t.Clone()));

        for (int i = 0; i < sequence.Length - 1; i++)
        {
            Tensor current = sequence[i];
            Tensor next = sequence[i + 1];

            int nodeIndex = FindOrCreateNode(current);
            nodes[nodeIndex].RecordNext(next);
        }

        FindOrCreateNode(sequence[sequence.Length - 1]);
        BuildNGrams(sequence);
    }

    private int FindOrCreateNode(Tensor tensor)
    {
        for (int i = 0; i < nodes.Count; i++)
        {
            if (CosineSimilarity(tensor, nodes[i].Value) >= similarityThreshold)
            {
                float alpha = 0.2f;
                for (int j = 0; j < tensor.Size; j++)
                {
                    nodes[i].Value.Data[j] = alpha * tensor.Data[j] + (1 - alpha) * nodes[i].Value.Data[j];
                }
                return i;
            }
        }

        nodes.Add(new TensorNode(tensor));
        return nodes.Count - 1;
    }

    private void BuildNGrams(Tensor[] sequence)
    {
        for (int n = 2; n <= maxContextWindow; n++)
        {
            if (sequence.Length < n)
                continue;

            for (int i = 0; i <= sequence.Length - n; i++)
            {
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
        bool found = false;
        foreach (var entry in nGrams[n])
        {
            if (ContextMatches(entry.context, context))
            {
                if (!entry.nextIndices.ContainsKey(nextIndex))
                    entry.nextIndices[nextIndex] = 0;
                entry.nextIndices[nextIndex]++;
                found = true;
                break;
            }
        }

        if (!found)
        {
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

            if (currentContext.Count > maxContextWindow)
            {
                currentContext.RemoveAt(0);
            }
        }

        return predictions.ToArray();
    }

    public List<(Tensor tensor, float confidence)> GetTopPredictions(Tensor[] context, int topN = 5)
    {
        if (context == null || context.Length == 0)
            return new List<(Tensor, float)>();

        var candidates = new Dictionary<int, float>();

        for (int n = maxContextWindow; n >= 2; n--)
        {
            if (nGrams.ContainsKey(n) && context.Length >= n - 1)
            {
                float weight = (float)n;
                TryAddPredictions(candidates, context, n, weight);
            }
        }

        if (context.Length > 0)
        {
            Tensor lastTensor = context[context.Length - 1];
            int nodeIndex = FindSimilarNode(lastTensor);

            if (nodeIndex >= 0)
            {
                var topNext = nodes[nodeIndex].GetTopNext(topN);
                foreach (var (tensor, score) in topNext)
                {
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

        List<Tensor> contextWindow = context
            .Skip(context.Length - contextSize)
            .Take(contextSize)
            .ToList();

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
                break;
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

    public Tensor[] ContinueSequence(int count = 10, bool useBlending = false)
    {
        if (fullSequence.Count == 0)
            return new Tensor[0];

        int contextSize = Math.Min(maxContextWindow - 1, fullSequence.Count);
        Tensor[] context = fullSequence
            .Skip(fullSequence.Count - contextSize)
            .Take(contextSize)
            .ToArray();

        return PredictNext(context, count, useBlending);
    }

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
}
