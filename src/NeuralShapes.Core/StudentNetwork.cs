using System.Diagnostics;

namespace NeuralShapes.Core;

/// <summary>
/// Полносвязный многослойный персептрон с сигмоидой и обучением методом обратного распространения ошибки.
/// structure содержит размеры всех слоёв вместе с входным и выходным: например 400, 64, 32, 4.
/// </summary>
public sealed class StudentNetwork : BaseNetwork
{
    public const int RequiredInputCount = Sample.SensorCount;
    public const int RequiredOutputCount = Sample.ClassCount;
    private const double SensorScale = 200.0;
    public const int DefaultParallelBatchSize = 32;

    private readonly int[] _structure;
    // weights[layer][neuron][previousNeuron], последний элемент — смещение (bias).
    private readonly double[][][] _weights;
    private readonly Random _random;
    private readonly object _sync = new();

    public int[] Structure => (int[])_structure.Clone();

    public double LearningRate
    {
        get => _learningRate;
        set
        {
            if (!double.IsFinite(value) || value <= 0.0 || value > 5.0)
                throw new ArgumentOutOfRangeException(nameof(value), "Скорость обучения должна быть в диапазоне (0; 5].");
            _learningRate = value;
        }
    }
    private double _learningRate = 0.12;

    public int MaxSingleSampleIterations { get; set; } = 10_000;

    /// <summary>Размер mini-batch в параллельном режиме обучения.</summary>
    public int ParallelBatchSize { get; set; } = DefaultParallelBatchSize;

    public StudentNetwork(int[] structure, double learningRate = 0.12, int? seed = null)
    {
        ArgumentNullException.ThrowIfNull(structure);
        if (structure.Length < 3)
            throw new ArgumentException("Нужны входной, хотя бы один скрытый и выходной слои.", nameof(structure));
        if (structure[0] != RequiredInputCount)
            throw new ArgumentException($"Входной слой должен содержать {RequiredInputCount} нейронов.", nameof(structure));
        if (structure[^1] != RequiredOutputCount)
            throw new ArgumentException($"Выходной слой должен содержать {RequiredOutputCount} нейрона — по одному на класс.", nameof(structure));
        if (structure.Any(size => size <= 0))
            throw new ArgumentException("Размер каждого слоя должен быть положительным.", nameof(structure));

        _structure = (int[])structure.Clone();
        _random = seed.HasValue ? new Random(seed.Value) : Random.Shared;
        LearningRate = learningRate;
        _weights = new double[structure.Length - 1][][];

        // Инициализация Xavier/Glorot: предотвращает слишком раннее насыщение сигмоиды.
        for (var layer = 0; layer < _weights.Length; layer++)
        {
            var fanIn = structure[layer];
            var fanOut = structure[layer + 1];
            var limit = Math.Sqrt(6.0 / (fanIn + fanOut));
            _weights[layer] = new double[fanOut][];
            for (var neuron = 0; neuron < fanOut; neuron++)
            {
                _weights[layer][neuron] = new double[fanIn + 1];
                for (var input = 0; input <= fanIn; input++)
                    _weights[layer][neuron][input] = (_random.NextDouble() * 2.0 - 1.0) * limit;
            }
        }
    }

    public override int Train(
        Sample sample,
        double acceptableError,
        bool parallel,
        CancellationToken cancellationToken = default)
    {
        ValidateTrainingSample(sample);
        ValidateAcceptableError(acceptableError);
        ValidateIterationLimit();
        _ = parallel; // Для одного образца используется online-SGD; параллелизм включается для наборов данных.

        lock (_sync)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var iterations = 0;
            var activations = Forward(sample.input);
            var error = CalculateLoss(activations[^1], sample.Target);

            while (error > acceptableError && iterations < MaxSingleSampleIterations)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Backpropagate(activations, sample.Target);
                iterations++;
                activations = Forward(sample.input);
                error = CalculateLoss(activations[^1], sample.Target);
            }

            sample.ProcessPrediction(activations[^1]);
            return iterations;
        }
    }

    public override double TrainOnDataSet(
        SamplesSet samplesSet,
        int epochsCount,
        double acceptableError,
        bool parallel,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(samplesSet);
        if (samplesSet.Count == 0)
            throw new ArgumentException("Обучающая выборка не должна быть пустой.", nameof(samplesSet));
        if (epochsCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(epochsCount));
        ValidateAcceptableError(acceptableError);
        if (ParallelBatchSize <= 0 || ParallelBatchSize > 4096)
            throw new InvalidOperationException("ParallelBatchSize должен быть в диапазоне от 1 до 4096.");
        foreach (var sample in samplesSet)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ValidateTrainingSample(sample);
        }
        cancellationToken.ThrowIfCancellationRequested();

        var stopwatch = Stopwatch.StartNew();
        var indexes = Enumerable.Range(0, samplesSet.Count).ToArray();
        var error = double.PositiveInfinity;

        lock (_sync)
        {
            for (var epoch = 0; epoch < epochsCount && error > acceptableError; epoch++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Shuffle(indexes);
                var totalLoss = 0.0;

                if (!parallel)
                {
                    // Последовательный online-SGD: после каждого образца веса сразу обновляются.
                    foreach (var index in indexes)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        var sample = samplesSet[index];
                        var activations = Forward(sample.input);
                        totalLoss += CalculateLoss(activations[^1], sample.Target);
                        Backpropagate(activations, sample.Target);
                    }
                }
                else
                {
                    // Параллельный mini-batch SGD: градиенты внутри batch считаются
                    // на одних и тех же весах, затем усредняются и применяются разом.
                    for (var batchStart = 0; batchStart < indexes.Length; batchStart += ParallelBatchSize)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        var batchCount = Math.Min(ParallelBatchSize, indexes.Length - batchStart);
                        totalLoss += TrainParallelBatch(
                            samplesSet, indexes, batchStart, batchCount, cancellationToken);
                    }
                }

                error = totalLoss / samplesSet.Count;
                OnTrainProgress((epoch + 1.0) / epochsCount, error, stopwatch.Elapsed);
            }

            cancellationToken.ThrowIfCancellationRequested();
        }

        stopwatch.Stop();
        return error;
    }

    protected override double[] Compute(double[] input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Length != RequiredInputCount)
            throw new ArgumentException($"Сеть ожидает {RequiredInputCount} входных значений.", nameof(input));

        lock (_sync)
            return (double[])Forward(input)[^1].Clone();
    }

    /// <summary>Распространение сигнала от входа к выходу. Активности входных датчиков нормируются на 200.</summary>
    private double[][] Forward(double[] rawInput)
    {
        if (rawInput.Length != RequiredInputCount)
            throw new ArgumentException($"Сеть ожидает {RequiredInputCount} входных значений.", nameof(rawInput));

        var activations = new double[_structure.Length][];
        activations[0] = new double[RequiredInputCount];
        for (var i = 0; i < rawInput.Length; i++)
        {
            if (!double.IsFinite(rawInput[i]))
                throw new ArgumentException("Вход содержит NaN или бесконечность.", nameof(rawInput));
            activations[0][i] = rawInput[i] / SensorScale;
        }

        for (var layer = 0; layer < _weights.Length; layer++)
        {
            var previous = activations[layer];
            var current = new double[_structure[layer + 1]];
            for (var neuron = 0; neuron < current.Length; neuron++)
            {
                var weights = _weights[layer][neuron];
                var sum = weights[^1]; // bias имеет постоянный вход 1
                for (var i = 0; i < previous.Length; i++)
                    sum += weights[i] * previous[i];
                current[neuron] = Sigmoid(sum);
            }
            activations[layer + 1] = current;
        }

        return activations;
    }

    /// <summary>Обратный проход: δ выхода → δ скрытых слоёв → изменение весов и bias.</summary>
    private void Backpropagate(double[][] activations, double[] target)
    {
        var deltas = CalculateDeltas(activations, target);

        // Веса не меняются, пока не рассчитаны ВСЕ deltas: скрытые слои
        // должны использовать исходные веса следующего слоя.
        for (var layer = 0; layer < _weights.Length; layer++)
        {
            var previous = activations[layer];
            for (var neuron = 0; neuron < _weights[layer].Length; neuron++)
            {
                var delta = LearningRate * deltas[layer][neuron];
                var neuronWeights = _weights[layer][neuron];
                for (var i = 0; i < previous.Length; i++)
                    neuronWeights[i] += delta * previous[i];
                neuronWeights[^1] += delta;
            }
        }
    }

    private double[][] CalculateDeltas(double[][] activations, double[] target)
    {
        var deltas = new double[_weights.Length][];
        var outputLayer = _weights.Length - 1;
        var output = activations[^1];
        deltas[outputLayer] = new double[output.Length];

        // δ_j = y_j (1-y_j) (d_j-y_j)
        for (var j = 0; j < output.Length; j++)
        {
            var y = output[j];
            deltas[outputLayer][j] = y * (1.0 - y) * (target[j] - y);
        }

        // δ_i = y_i (1-y_i) Σ_j (δ_j * w_ji)
        for (var layer = outputLayer - 1; layer >= 0; layer--)
        {
            var layerActivation = activations[layer + 1];
            var nextDelta = deltas[layer + 1];
            var nextWeights = _weights[layer + 1];
            deltas[layer] = new double[layerActivation.Length];

            for (var i = 0; i < layerActivation.Length; i++)
            {
                var weightedError = 0.0;
                for (var j = 0; j < nextDelta.Length; j++)
                    weightedError += nextDelta[j] * nextWeights[j][i];
                var y = layerActivation[i];
                deltas[layer][i] = y * (1.0 - y) * weightedError;
            }
        }

        return deltas;
    }

    private double TrainParallelBatch(
        SamplesSet samplesSet,
        int[] indexes,
        int batchStart,
        int batchCount,
        CancellationToken cancellationToken)
    {
        var workerCount = Math.Min(Environment.ProcessorCount, batchCount);
        var partialGradients = new double[workerCount][][][];
        var partialLosses = new double[workerCount];
        var options = new ParallelOptions
        {
            MaxDegreeOfParallelism = workerCount
        };

        Parallel.For(0, workerCount, options, worker =>
        {
            var gradient = CreateZeroGradient();
            var start = batchStart + batchCount * worker / workerCount;
            var end = batchStart + batchCount * (worker + 1) / workerCount;
            var localLoss = 0.0;

            for (var position = start; position < end; position++)
            {
                if (cancellationToken.IsCancellationRequested)
                    break;
                var sample = samplesSet[indexes[position]];
                var activations = Forward(sample.input);
                localLoss += CalculateLoss(activations[^1], sample.Target);
                var deltas = CalculateDeltas(activations, sample.Target);
                AccumulateGradient(gradient, activations, deltas);
            }

            partialGradients[worker] = gradient;
            partialLosses[worker] = localLoss;
        });

        cancellationToken.ThrowIfCancellationRequested();

        var combinedGradient = CreateZeroGradient();
        var totalLoss = 0.0;
        for (var worker = 0; worker < workerCount; worker++)
        {
            totalLoss += partialLosses[worker];
            AddGradient(combinedGradient, partialGradients[worker]);
        }

        ApplyAveragedGradient(combinedGradient, batchCount);
        return totalLoss;
    }

    private double[][][] CreateZeroGradient()
    {
        var gradient = new double[_weights.Length][][];
        for (var layer = 0; layer < _weights.Length; layer++)
        {
            gradient[layer] = new double[_weights[layer].Length][];
            for (var neuron = 0; neuron < _weights[layer].Length; neuron++)
                gradient[layer][neuron] = new double[_weights[layer][neuron].Length];
        }
        return gradient;
    }

    private static void AccumulateGradient(
        double[][][] gradient,
        double[][] activations,
        double[][] deltas)
    {
        for (var layer = 0; layer < gradient.Length; layer++)
        {
            var previous = activations[layer];
            for (var neuron = 0; neuron < gradient[layer].Length; neuron++)
            {
                var delta = deltas[layer][neuron];
                for (var input = 0; input < previous.Length; input++)
                    gradient[layer][neuron][input] += delta * previous[input];
                // Последний элемент — градиент bias, для которого вход равен единице.
                gradient[layer][neuron][^1] += delta;
            }
        }
    }

    private static void AddGradient(double[][][] destination, double[][][] source)
    {
        for (var layer = 0; layer < destination.Length; layer++)
        for (var neuron = 0; neuron < destination[layer].Length; neuron++)
        for (var input = 0; input < destination[layer][neuron].Length; input++)
            destination[layer][neuron][input] += source[layer][neuron][input];
    }

    private void ApplyAveragedGradient(double[][][] gradient, int sampleCount)
    {
        var scale = LearningRate / sampleCount;
        for (var layer = 0; layer < _weights.Length; layer++)
        for (var neuron = 0; neuron < _weights[layer].Length; neuron++)
        for (var input = 0; input < _weights[layer][neuron].Length; input++)
            _weights[layer][neuron][input] += scale * gradient[layer][neuron][input];
    }

    private static double Sigmoid(double value)
    {
        // Ветвление предотвращает overflow для больших по модулю аргументов.
        if (value >= 0.0)
        {
            var z = Math.Exp(-value);
            return 1.0 / (1.0 + z);
        }

        var e = Math.Exp(value);
        return e / (1.0 + e);
    }

    private static double CalculateLoss(double[] actual, double[] target)
    {
        var loss = 0.0;
        for (var i = 0; i < actual.Length; i++)
        {
            var difference = target[i] - actual[i];
            loss += 0.5 * difference * difference;
        }
        return loss;
    }

    private void Shuffle(int[] indexes)
    {
        for (var i = indexes.Length - 1; i > 0; i--)
        {
            var j = _random.Next(i + 1);
            (indexes[i], indexes[j]) = (indexes[j], indexes[i]);
        }
    }

    private static void ValidateTrainingSample(Sample? sample)
    {
        ArgumentNullException.ThrowIfNull(sample);
        if ((int)sample.actualClass is < 0 or >= RequiredOutputCount)
            throw new ArgumentException("Для обучения нужен образец с одним из четырёх известных классов.", nameof(sample));
        if (sample.input.Length != RequiredInputCount)
            throw new ArgumentException($"У образца должно быть {RequiredInputCount} входов.", nameof(sample));
        if (sample.input.Any(value => !double.IsFinite(value)))
            throw new ArgumentException("Входной вектор образца содержит NaN или бесконечность.", nameof(sample));
        if (sample.Target.Length != RequiredOutputCount)
            throw new ArgumentException($"У образца должно быть {RequiredOutputCount} целевых выходов.", nameof(sample));

        for (var i = 0; i < RequiredOutputCount; i++)
        {
            var expected = i == (int)sample.actualClass ? 1.0 : 0.0;
            if (!double.IsFinite(sample.Target[i]) || sample.Target[i] != expected)
                throw new ArgumentException("Целевой вектор должен быть one-hot и соответствовать фактическому классу.", nameof(sample));
        }
    }

    private static void ValidateAcceptableError(double acceptableError)
    {
        if (!double.IsFinite(acceptableError) || acceptableError < 0.0)
            throw new ArgumentOutOfRangeException(nameof(acceptableError), "Порог ошибки должен быть конечным неотрицательным числом.");
    }

    private void ValidateIterationLimit()
    {
        if (MaxSingleSampleIterations <= 0)
            throw new InvalidOperationException("MaxSingleSampleIterations должен быть положительным.");
    }
}
