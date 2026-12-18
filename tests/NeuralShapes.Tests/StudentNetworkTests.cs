using Microsoft.VisualStudio.TestTools.UnitTesting;
using NeuralShapes.Core;

namespace NeuralShapes.Tests;

[TestClass]
public sealed class StudentNetworkTests
{
    [TestMethod]
    public void Constructor_RejectsWrongSensorCount()
    {
        Assert.ThrowsExactly<ArgumentException>(() => new StudentNetwork([399, 16, 8, 4]));
    }

    [TestMethod]
    public void Constructor_RejectsWrongNumberOfClasses()
    {
        Assert.ThrowsExactly<ArgumentException>(() => new StudentNetwork([400, 16, 8, 3]));
    }

    [TestMethod]
    public void Constructor_AcceptsTwoHiddenLayersAndReturnsDefensiveStructureCopy()
    {
        var network = new StudentNetwork([400, 12, 7, 4], seed: 7);
        CollectionAssert.AreEqual(new[] { 400, 12, 7, 4 }, network.Structure);

        var returned = network.Structure;
        returned[0] = 1;
        Assert.AreEqual(400, network.Structure[0], "Structure must be returned as a defensive copy.");
    }

    [TestMethod]
    public void GenerateImage_CreatesFourClassesAnd400ProjectionSensors()
    {
        var generator = new GenerateImage(seed: 123);

        foreach (var type in new[]
                 {
                     FigureType.Triangle, FigureType.Rectangle, FigureType.Circle, FigureType.Sinusiod
                 })
        {
            var sample = generator.GenerateFigure(type);
            Assert.AreEqual(type, sample.actualClass);
            Assert.AreEqual(400, sample.input.Length);
            Assert.AreEqual(4, sample.Output.Length);
            Assert.AreEqual(1.0, sample.Output[(int)type]);
            Assert.AreEqual(1.0, sample.Output.Sum());
            Assert.IsTrue(sample.input.All(value => value >= 0.0 && value <= 200.0));
            Assert.IsTrue(sample.input.Sum() > 0.0, "Generated contour must contain black pixels.");

            for (var y = 0; y < GenerateImage.Height; y++)
            {
                var expectedRowCount = Enumerable.Range(0, GenerateImage.Width)
                    .Count(x => generator.img[y, x]);
                Assert.AreEqual((double)expectedRowCount, sample.input[y], $"Row sensor {y} is incorrect.");
            }

            for (var x = 0; x < GenerateImage.Width; x++)
            {
                var expectedColumnCount = Enumerable.Range(0, GenerateImage.Height)
                    .Count(y => generator.img[y, x]);
                Assert.AreEqual((double)expectedColumnCount, sample.input[GenerateImage.Height + x],
                    $"Column sensor {x} is incorrect.");
            }
        }
    }

    [TestMethod]
    public void GenerateImage_ChangesPositionAndSizeAcrossRandomSamples()
    {
        var generator = new GenerateImage(seed: 2026);
        var first = generator.GenerateFigure(FigureType.Circle).input;
        var changed = false;

        for (var i = 0; i < 30; i++)
        {
            var next = generator.GenerateFigure(FigureType.Circle).input;
            if (!first.SequenceEqual(next))
            {
                changed = true;
                break;
            }
        }

        Assert.IsTrue(changed, "Random generation should vary geometry rather than repeat a fixed template.");
    }

    [TestMethod]
    public void Predict_ReturnsOneOfFourClassesAndFiniteOutputs()
    {
        var network = new StudentNetwork([400, 24, 12, 4], seed: 3);
        var sample = new GenerateImage(seed: 9).GenerateFigure(FigureType.Triangle);

        var originalTarget = (double[])sample.Target.Clone();
        var predicted = network.Predict(sample);

        CollectionAssert.AreEqual(originalTarget, sample.Target,
            "Prediction must not overwrite the one-hot training target.");
        Assert.IsTrue(Enum.IsDefined(predicted));
        Assert.AreEqual(4, sample.Output.Length);
        Assert.IsTrue(sample.Output.All(value => double.IsFinite(value) && value > 0.0 && value < 1.0));
        Assert.IsTrue(sample.error.All(double.IsFinite));
    }

    [TestMethod]
    public void Backpropagation_ReducesTrainingLossOnSeparableExamples()
    {
        var network = new StudentNetwork([400, 18, 10, 4], learningRate: 0.25, seed: 11);
        var dataset = CreateEasyDataset(repeatsPerClass: 10);
        var initialLoss = AverageLoss(network, dataset);

        var finalLoss = network.TrainOnDataSet(dataset, epochsCount: 220, acceptableError: 0.0005, parallel: false);
        var measuredLoss = AverageLoss(network, dataset);

        Assert.IsTrue(finalLoss < initialLoss, $"Training loss should fall. Initial={initialLoss}, reported={finalLoss}.");
        Assert.IsTrue(measuredLoss < initialLoss * 0.55,
            $"Expected a clear loss decrease. Initial={initialLoss:F5}, final={measuredLoss:F5}.");
    }


    [TestMethod]
    public void TrainOnGeneratedShapes_ProducesFiniteLossAndOutputs()
    {
        var generator = new GenerateImage(seed: 91);
        var dataset = new SamplesSet();
        for (var i = 0; i < 16; i++)
            dataset.AddSample(generator.GenerateFigure((FigureType)(i % 4)));

        var network = new StudentNetwork([400, 20, 10, 4], learningRate: 0.1, seed: 33);
        var loss = network.TrainOnDataSet(dataset, epochsCount: 6, acceptableError: 0.0, parallel: false);

        Assert.IsTrue(double.IsFinite(loss));
        foreach (var sample in dataset)
        {
            network.Predict(sample);
            Assert.IsTrue(sample.Output.All(value => double.IsFinite(value)));
        }
    }

    [TestMethod]
    public void TrainOnDataSet_RaisesProgressEvents()
    {
        var network = new StudentNetwork([400, 10, 4], learningRate: 0.15, seed: 6);
        var dataset = CreateEasyDataset(repeatsPerClass: 2);
        var notifications = 0;
        network.TrainProgress += (_, _, _) => notifications++;

        network.TrainOnDataSet(dataset, epochsCount: 3, acceptableError: 0.0, parallel: false);

        Assert.IsTrue(notifications >= 3);
    }

    [TestMethod]
    public void ParallelMiniBatchTraining_ReducesLossOnSeparableExamples()
    {
        var network = new StudentNetwork([400, 18, 10, 4], learningRate: 0.12, seed: 19)
        {
            ParallelBatchSize = 8
        };
        var dataset = CreateEasyDataset(repeatsPerClass: 12);
        var initialLoss = AverageLoss(network, dataset);

        network.TrainOnDataSet(dataset, epochsCount: 100, acceptableError: 0.0, parallel: true);
        var finalLoss = AverageLoss(network, dataset);

        Assert.IsTrue(finalLoss < initialLoss,
            $"Parallel mini-batch training should reduce loss. Initial={initialLoss:F6}, final={finalLoss:F6}.");
    }

    [TestMethod]
    public void SameSeed_CreatesIdenticalInitialWeightsForFairModeComparison()
    {
        var first = new StudentNetwork([400, 12, 8, 4], seed: 12_345);
        var second = new StudentNetwork([400, 12, 8, 4], seed: 12_345);
        var sample = CreateEasyDataset(repeatsPerClass: 1)[2];

        first.Predict(sample);
        var firstOutput = (double[])sample.Output.Clone();
        second.Predict(sample);

        CollectionAssert.AreEqual(firstOutput, sample.Output,
            "The same seed should reproduce the same initial network weights.");
    }

    [TestMethod]
    public void TrainOnDataSet_PreCancelledTokenDoesNotChangeNetworkWeights()
    {
        var network = new StudentNetwork([400, 10, 4], seed: 31);
        var sample = CreateEasyDataset(repeatsPerClass: 1)[0];
        network.Predict(sample);
        var before = (double[])sample.Output.Clone();
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();

        Assert.ThrowsExactly<OperationCanceledException>(() => network.TrainOnDataSet(
            CreateEasyDataset(repeatsPerClass: 2),
            epochsCount: 10,
            acceptableError: 0.0,
            parallel: false,
            cancellationToken: cancellation.Token));

        network.Predict(sample);
        var after = sample.Output;
        CollectionAssert.AreEqual(before, after,
            "Cancellation before training starts must not modify weights.");
    }

    [TestMethod]
    public void SingleSampleTraining_RespectsIterationLimit()
    {
        var network = new StudentNetwork([400, 10, 4], learningRate: 0.1, seed: 4)
        {
            MaxSingleSampleIterations = 5
        };
        var sample = CreateEasyDataset(repeatsPerClass: 1)[0];

        var iterations = network.Train(sample, acceptableError: 0.0, parallel: false);

        Assert.IsTrue(iterations is >= 0 and <= 5);
    }

    [TestMethod]
    public void Train_RejectsUnlabelledSample()
    {
        var network = new StudentNetwork([400, 10, 4], seed: 2);
        var unlabelled = new Sample(new double[400], 4);

        Assert.ThrowsExactly<ArgumentException>(() => network.Train(unlabelled, 0.01, parallel: false));
    }

    [TestMethod]
    public void TrainOnDataSet_ValidatesEntireDatasetBeforeChangingWeights()
    {
        var network = new StudentNetwork([400, 10, 4], seed: 77);
        var valid = CreateEasyDataset(repeatsPerClass: 1)[0];
        var invalidInput = new double[400];
        invalidInput[3] = double.NaN;
        var invalid = new Sample(invalidInput, 4, FigureType.Rectangle);
        var dataset = new SamplesSet();
        dataset.AddSample(valid);
        dataset.AddSample(invalid);

        network.Predict(valid);
        var before = (double[])valid.Output.Clone();
        Assert.ThrowsExactly<ArgumentException>(() => network.TrainOnDataSet(dataset, 5, 0.0, parallel: false));
        network.Predict(valid);
        var after = valid.Output;

        CollectionAssert.AreEqual(before, after,
            "Invalid samples must be rejected before the first gradient update.");
    }

    [TestMethod]
    public void TestNeuralNetwork_RejectsEmptyTestSet()
    {
        var network = new StudentNetwork([400, 10, 4], seed: 1);
        Assert.ThrowsExactly<InvalidOperationException>(() => new SamplesSet().TestNeuralNetwork(network));
    }

    private static SamplesSet CreateEasyDataset(int repeatsPerClass)
    {
        var result = new SamplesSet();
        for (var type = 0; type < 4; type++)
        for (var repeat = 0; repeat < repeatsPerClass; repeat++)
        {
            var input = new double[400];
            input[type] = 200.0;
            input[20 + type] = 160.0;
            input[100 + type] = 25.0 + repeat;
            result.AddSample(new Sample(input, 4, (FigureType)type));
        }
        return result;
    }

    private static double AverageLoss(StudentNetwork network, SamplesSet dataset)
    {
        var sum = 0.0;
        foreach (var sample in dataset)
        {
            network.Predict(sample);
            sum += sample.EstimatedError();
        }
        return sum / dataset.Count;
    }
}
