using System.Collections;

namespace NeuralShapes.Core;

/// <summary>Порядок значений сохранён совместимым с исходным заданием.</summary>
public enum FigureType : byte
{
    Triangle = 0,
    Rectangle = 1,
    Circle = 2,
    Sinusiod = 3,
    Undef = 4
}

/// <summary>Один образ: 400 сигналов датчиков, целевой/фактический класс и ответы сети.</summary>
public sealed class Sample
{
    public const int SensorCount = 400;
    public const int ClassCount = 4;

    public double[] input;
    public double[] error;
    public FigureType actualClass;
    public FigureType recognizedClass;
    public double[] Output { get; private set; }
    public double[] Target { get; }

    public Sample(double[] inputValues, int classesCount, FigureType sampleClass = FigureType.Undef)
    {
        ArgumentNullException.ThrowIfNull(inputValues);
        if (inputValues.Length != SensorCount)
            throw new ArgumentException($"Ожидалось {SensorCount} входных датчиков, получено {inputValues.Length}.", nameof(inputValues));
        if (classesCount != ClassCount)
            throw new ArgumentOutOfRangeException(nameof(classesCount), "Для этого задания поддерживаются ровно 4 класса.");
        if (sampleClass != FigureType.Undef && (int)sampleClass >= classesCount)
            throw new ArgumentOutOfRangeException(nameof(sampleClass));

        input = (double[])inputValues.Clone();
        error = new double[classesCount];
        Target = new double[classesCount];
        Output = new double[classesCount];
        actualClass = sampleClass;
        recognizedClass = FigureType.Undef;

        if (sampleClass != FigureType.Undef)
        {
            Target[(int)sampleClass] = 1.0;
            Output[(int)sampleClass] = 1.0;
        }
    }

    /// <summary>Перезаписывает выходной вектор реакцией сети и возвращает класс с наибольшим выходом.</summary>
    public FigureType ProcessPrediction(double[] neuralOutput)
    {
        ArgumentNullException.ThrowIfNull(neuralOutput);
        if (neuralOutput.Length != ClassCount)
            throw new ArgumentException($"Ожидалось {ClassCount} выходов сети.", nameof(neuralOutput));

        Output = (double[])neuralOutput.Clone();
        Array.Clear(error, 0, error.Length);
        recognizedClass = FigureType.Triangle;

        for (var i = 0; i < Output.Length; i++)
        {
            error[i] = Output[i] - (i == (int)actualClass ? 1.0 : 0.0);
            if (Output[i] > Output[(int)recognizedClass])
                recognizedClass = (FigureType)i;
        }

        return recognizedClass;
    }

    /// <summary>Половина суммы квадратов ошибок выходных нейронов.</summary>
    public double EstimatedError()
    {
        var result = 0.0;
        for (var i = 0; i < error.Length; i++)
            result += 0.5 * error[i] * error[i];
        return result;
    }

    public void updateErrorVector(double[] errorVector)
    {
        ArgumentNullException.ThrowIfNull(errorVector);
        if (errorVector.Length != error.Length)
            throw new ArgumentException("Размер вектора ошибок не совпадает с количеством классов.", nameof(errorVector));
        for (var i = 0; i < errorVector.Length; i++)
            errorVector[i] += error[i];
    }

    public bool Correct() => actualClass == recognizedClass;

    public override string ToString()
        => $"Фактический класс: {actualClass}; распознан: {recognizedClass}; выходы: {string.Join("; ", Output.Select(v => v.ToString("F4")))}";
}

/// <summary>Набор образов для обучения или тестирования.</summary>
public sealed class SamplesSet : IReadOnlyList<Sample>
{
    public List<Sample> samples = [];

    public int Count => samples.Count;
    public Sample this[int index] => samples[index];

    public void AddSample(Sample sample)
    {
        ArgumentNullException.ThrowIfNull(sample);
        samples.Add(sample);
    }

    public double TestNeuralNetwork(BaseNetwork network)
    {
        ArgumentNullException.ThrowIfNull(network);
        if (Count == 0)
            throw new InvalidOperationException("Нельзя оценить точность на пустой выборке.");

        var correct = 0;
        foreach (var sample in samples)
            if (network.Predict(sample) == sample.actualClass)
                correct++;

        return (double)correct / Count;
    }

    public IEnumerator<Sample> GetEnumerator() => samples.GetEnumerator();
    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
