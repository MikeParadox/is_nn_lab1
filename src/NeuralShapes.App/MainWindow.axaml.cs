using System.Globalization;
using System.Diagnostics;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Threading;
using NeuralShapes.App.Views;
using NeuralShapes.Core;

namespace NeuralShapes.App;

public partial class MainWindow : Window
{
    private readonly GenerateImage _generator = new();
    private Sample? _currentSample;
    private StudentNetwork? _network;
    private bool _hasTrainingRun;
    private bool _isBusy;
    private CancellationTokenSource? _trainingCts;

    public MainWindow()
    {
        InitializeComponent();
        Canvas.Pixels = _generator.img;
        Canvas.PointerPressed += (_, _) => GenerateCurrentSample();
        GenerateCurrentSample();
    }

    private void GenerateButton_OnClick(object? sender, RoutedEventArgs e) => GenerateCurrentSample();

    private void GenerateCurrentSample()
    {
        if (_isBusy)
            return;

        _currentSample = _generator.GenerateFigure();
        Canvas.Pixels = _generator.img;
        Canvas.InvalidateVisual();
        ActualClassText.Text = $"Класс: {GetClassName(_currentSample.actualClass)}";
        PredictionText.Text = "Новый образ создан. Нажмите «Распознать», чтобы получить ответ сети.";
        OutputVectorText.Text = "Треугольник: —   Прямоугольник: —   Окружность: —   Синусоида: —";
    }

    private void RecognizeButton_OnClick(object? sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            SetStatus("Распознавание заблокировано, пока выполняется обучение или проверка.");
            return;
        }

        try
        {
            var network = EnsureNetwork();
            network.LearningRate = ParseDouble(LearningRateBox.Text, "Скорость обучения");
            if (_currentSample is null)
                GenerateCurrentSample();

            var predicted = network.Predict(_currentSample!);
            var correct = predicted == _currentSample!.actualClass;
            PredictionText.Text = $"Ответ сети: {GetClassName(predicted)} — {(correct ? "верно" : "ошибка")}";
            PredictionText.Foreground = Avalonia.Media.Brushes.Black;
            OutputVectorText.Text = FormatOutputs(_currentSample.Output);
            StatusText.Text = _hasTrainingRun
                ? "Распознавание выполнено обученной сетью (возможно, после прерванного дообучения)."
                : "Сеть пока не обучена: это ответ случайно инициализированных весов.";
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка распознавания: {ex.Message}");
        }
    }

    private void CreateNetworkButton_OnClick(object? sender, RoutedEventArgs e)
    {
        try
        {
            _network = CreateNetworkFromControls();
            _hasTrainingRun = false;
            NetworkInfoText.Text = $"Архитектура: {string.Join(" → ", _network.Structure)}. Параметров весов: {CountParameters(_network.Structure):N0}. Seed: {RandomSeedBox.Text}.";
            SetStatus("Новая сеть создана. Теперь можно обучить её на сгенерированных образцах.");
            TrainingProgress.Value = 0;
        }
        catch (Exception ex)
        {
            SetStatus($"Не удалось создать сеть: {ex.Message}");
        }
    }

    private async void TrainButton_OnClick(object? sender, RoutedEventArgs e)
    {
        StudentNetwork? network = null;
        CancellationTokenSource? cts = null;
        TrainProgressHandler? progressHandler = null;
        var trainingStarted = false;

        try
        {
            network = EnsureNetwork();
            network.LearningRate = ParseDouble(LearningRateBox.Text, "Скорость обучения");
            network.ParallelBatchSize = ParseInt(BatchSizeBox.Text, "Размер mini-batch", 1, 4096);
            var seed = ParseInt(RandomSeedBox.Text, "Seed", 0, int.MaxValue);
            var sampleCount = ParseInt(SamplesCountBox.Text, "Количество образов", 4, 100_000);
            var epochs = ParseInt(EpochsCountBox.Text, "Количество эпох", 1, 100_000);
            var acceptableError = ParseDouble(AcceptableErrorBox.Text, "Допустимая ошибка");
            var parallel = TrainingModeBox.SelectedIndex == 1;
            var modeName = parallel ? "параллельный mini-batch SGD" : "последовательный online-SGD";

            cts = new CancellationTokenSource();
            _trainingCts = cts;
            SetTrainingUi(active: true, canStop: true);
            StatusText.Text = $"Формируется сбалансированная обучающая выборка для режима «{modeName}»…";

            var dataset = await Task.Run(
                () => CreateBalancedDataSet(sampleCount, seed ^ 0x2F6E2B1, cts.Token),
                cts.Token);
            cts.Token.ThrowIfCancellationRequested();

            StatusText.Text = $"Сформировано {dataset.Count:N0} образцов. Начинается обучение: {modeName}…";
            progressHandler = (progress, error, elapsed) => OnTrainProgress(progress, error, elapsed, cts.Token);
            network.TrainProgress += progressHandler;
            trainingStarted = true;
            var stopwatch = Stopwatch.StartNew();

            var finalError = await Task.Run(
                () => network.TrainOnDataSet(
                    dataset,
                    epochs,
                    acceptableError,
                    parallel,
                    cts.Token),
                cts.Token);

            cts.Token.ThrowIfCancellationRequested();
            stopwatch.Stop();
            _hasTrainingRun = true;
            TrainingProgress.Value = 100;
            var elapsedText = stopwatch.Elapsed.ToString(@"mm\:ss\.fff", CultureInfo.InvariantCulture);
            SetStatus($"Обучение завершено ({modeName}). Средняя ошибка: {finalError:F6}; время: {elapsedText}. Сеть готова к проверке.");
        }
        catch (OperationCanceledException) when (cts?.IsCancellationRequested == true)
        {
            if (trainingStarted)
                _hasTrainingRun = true;
            SetStatus(trainingStarted
                ? "Обучение остановлено. Состояние сети сохранено; уже выполненные обновления весов не откатываются. Распознавание снова доступно."
                : "Создание обучающей выборки остановлено. Обучение ещё не начиналось.");
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка обучения: {ex.Message}");
        }
        finally
        {
            if (network is not null && progressHandler is not null)
                network.TrainProgress -= progressHandler;
            CompleteTrainingSession(cts);
        }
    }

    private async void TrainOneButton_OnClick(object? sender, RoutedEventArgs e)
    {
        CancellationTokenSource? cts = null;
        var trainingStarted = false;

        try
        {
            var network = EnsureNetwork();
            network.LearningRate = ParseDouble(LearningRateBox.Text, "Скорость обучения");
            if (_currentSample is null || _currentSample.actualClass == FigureType.Undef)
                GenerateCurrentSample();

            cts = new CancellationTokenSource();
            _trainingCts = cts;
            SetTrainingUi(active: true, canStop: true);
            trainingStarted = true;

            var iterations = await Task.Run(
                () => network.Train(_currentSample!, acceptableError: 0.002, parallel: false, cancellationToken: cts.Token),
                cts.Token);

            cts.Token.ThrowIfCancellationRequested();
            _hasTrainingRun = true;
            network.Predict(_currentSample!);
            OutputVectorText.Text = FormatOutputs(_currentSample!.Output);
            PredictionText.Text = $"После дообучения: {GetClassName(_currentSample.recognizedClass)}; итераций: {iterations:N0}.";
            SetStatus("Выполнено обучение на одном образе. Для оценки обобщения используйте отдельную тестовую выборку.");
        }
        catch (OperationCanceledException) when (cts?.IsCancellationRequested == true)
        {
            if (trainingStarted)
                _hasTrainingRun = true;
            SetStatus("Дообучение одного образа остановлено. Состояние сети сохранено; уже выполненные обновления не откатываются.");
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка обучения на одном образе: {ex.Message}");
        }
        finally
        {
            CompleteTrainingSession(cts);
        }
    }

    private void StopTrainingButton_OnClick(object? sender, RoutedEventArgs e)
    {
        if (_trainingCts is null || _trainingCts.IsCancellationRequested)
            return;

        StopTrainingButton.IsEnabled = false;
        StatusText.Text = "Запрошена остановка. Распознавание останется недоступным до завершения текущего вычислительного шага…";
        _trainingCts.Cancel();
    }

    private async void TestButton_OnClick(object? sender, RoutedEventArgs e)
    {
        try
        {
            var network = EnsureNetwork();
            var sampleCount = ParseInt(SamplesCountBox.Text, "Количество тестовых образов", 4, 100_000);
            var seed = ParseInt(RandomSeedBox.Text, "Seed", 0, int.MaxValue);
            SetTrainingUi(active: true, canStop: false);
            StatusText.Text = "Генерируется независимая тестовая выборка…";
            var dataset = await Task.Run(
                () => CreateBalancedDataSet(sampleCount, seed ^ 0x5F3759DF));
            var accuracy = await Task.Run(() => dataset.TestNeuralNetwork(network));
            SetStatus($"Точность на независимой выборке ({sampleCount:N0} образцов): {accuracy:P2}.");
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка тестирования: {ex.Message}");
        }
        finally
        {
            SetTrainingUi(active: false, canStop: false);
        }
    }

    private StudentNetwork EnsureNetwork()
    {
        if (_network is null)
        {
            _network = CreateNetworkFromControls();
            NetworkInfoText.Text = $"Архитектура: {string.Join(" → ", _network.Structure)}. Параметров весов: {CountParameters(_network.Structure):N0}. Seed: {RandomSeedBox.Text}.";
        }
        return _network;
    }

    private StudentNetwork CreateNetworkFromControls()
    {
        var structure = (StructureBox.Text ?? string.Empty)
            .Split([';', ',', ' ', '\t'], StringSplitOptions.RemoveEmptyEntries)
            .Select(token => int.Parse(token, CultureInfo.InvariantCulture))
            .ToArray();

        if (structure.Length != 4)
            throw new FormatException("По условию нужны входной слой, ровно два скрытых слоя и выходной: например 400;64;32;4.");
        if (structure[0] != Sample.SensorCount || structure[^1] != Sample.ClassCount)
            throw new FormatException("Первый слой должен иметь 400 нейронов, последний — 4.");

        var learningRate = ParseDouble(LearningRateBox.Text, "Скорость обучения");
        var seed = ParseInt(RandomSeedBox.Text, "Seed", 0, int.MaxValue);
        return new StudentNetwork(structure, learningRate, seed);
    }

    private static SamplesSet CreateBalancedDataSet(int count, int seed, CancellationToken cancellationToken = default)
    {
        var generator = new GenerateImage(seed);
        var set = new SamplesSet();
        for (var i = 0; i < count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var type = (FigureType)(i % Sample.ClassCount);
            set.AddSample(generator.GenerateFigure(type));
        }
        return set;
    }

    private void OnTrainProgress(double progress, double error, TimeSpan elapsed, CancellationToken token)
    {
        Dispatcher.UIThread.Post(() =>
        {
            if (token.IsCancellationRequested || _trainingCts is null || _trainingCts.Token != token)
                return;

            TrainingProgress.Value = Math.Clamp(progress * 100.0, 0.0, 100.0);
            StatusText.Text = $"Обучение: {progress:P0}; средняя ошибка: {error:F6}; прошло: {elapsed:mm\\:ss}.";
        });
    }

    private void CompleteTrainingSession(CancellationTokenSource? cts)
    {
        if (cts is not null)
        {
            if (ReferenceEquals(_trainingCts, cts))
                _trainingCts = null;
            cts.Dispose();
        }

        // Вызывается только после завершения worker Task. Поэтому здесь уже
        // можно снова разрешить Predict/recognition без конкуренции с обучением.
        SetTrainingUi(active: false, canStop: false);
    }

    private void SetTrainingUi(bool active, bool canStop)
    {
        _isBusy = active;
        GenerateButton.IsEnabled = !active;
        RecognizeButton.IsEnabled = !active;
        CreateNetworkButton.IsEnabled = !active;
        TrainButton.IsEnabled = !active;
        TrainOneButton.IsEnabled = !active;
        TestButton.IsEnabled = !active;
        StructureBox.IsEnabled = !active;
        LearningRateBox.IsEnabled = !active;
        RandomSeedBox.IsEnabled = !active;
        SamplesCountBox.IsEnabled = !active;
        EpochsCountBox.IsEnabled = !active;
        AcceptableErrorBox.IsEnabled = !active;
        TrainingModeBox.IsEnabled = !active;
        BatchSizeBox.IsEnabled = !active;
        StopTrainingButton.IsEnabled = active && canStop;

        if (active)
            TrainingProgress.Value = 0;
    }

    private void SetStatus(string message) => StatusText.Text = message;

    private static int ParseInt(string? text, string name, int min, int max)
    {
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var value) || value < min || value > max)
            throw new FormatException($"Поле «{name}» должно быть целым числом от {min} до {max}.");
        return value;
    }

    private static double ParseDouble(string? text, string name)
    {
        if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var value) || !double.IsFinite(value))
            throw new FormatException($"Поле «{name}» должно содержать конечное число; используйте точку как десятичный разделитель.");
        return value;
    }

    private static string GetClassName(FigureType type) => type switch
    {
        FigureType.Triangle => "треугольник",
        FigureType.Rectangle => "прямоугольник",
        FigureType.Circle => "окружность",
        FigureType.Sinusiod => "синусоида",
        _ => "не определён"
    };

    private static string FormatOutputs(double[] outputs)
    {
        var names = new[] { "Треугольник", "Прямоугольник", "Окружность", "Синусоида" };
        return string.Join("   ", outputs.Select((value, index) => $"{names[index]}: {value:F3}"));
    }

    private static long CountParameters(int[] structure)
    {
        long count = 0;
        for (var i = 1; i < structure.Length; i++)
            count += (long)structure[i] * (structure[i - 1] + 1L);
        return count;
    }
}
