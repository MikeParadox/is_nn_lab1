namespace NeuralShapes.Core;

public delegate void TrainProgressHandler(double progress, double error, TimeSpan elapsed);

/// <summary>Общий контракт для сети, обучаемой с учителем.</summary>
public abstract class BaseNetwork
{
    public event TrainProgressHandler? TrainProgress;

    /// <summary>Обучить сеть на одном размеченном образце; обучение можно отменить токеном.</summary>
    public abstract int Train(
        Sample sample,
        double acceptableError,
        bool parallel,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Обучить сеть на всей выборке до порога ошибки или лимита эпох.
    /// В StudentNetwork параметр parallel включает mini-batch SGD.
    /// </summary>
    public abstract double TrainOnDataSet(
        SamplesSet samplesSet,
        int epochsCount,
        double acceptableError,
        bool parallel,
        CancellationToken cancellationToken = default);

    protected abstract double[] Compute(double[] input);

    /// <summary>Возвращает предсказанный класс и записывает выходы сети в образец.</summary>
    public FigureType Predict(Sample sample)
    {
        ArgumentNullException.ThrowIfNull(sample);
        return sample.ProcessPrediction(Compute(sample.input));
    }

    protected virtual void OnTrainProgress(double progress, double error, TimeSpan elapsed)
        => TrainProgress?.Invoke(progress, error, elapsed);
}
