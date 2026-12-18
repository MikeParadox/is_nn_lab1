namespace NeuralShapes.Core;

/// <summary>
/// Генератор чёрно-белых контуров на холсте 200x200. img[y,x] == true означает чёрный пиксель.
/// Вход сети формируется из проекций: первые 200 значений — суммы по строкам,
/// следующие 200 — суммы по столбцам.
/// </summary>
public sealed class GenerateImage
{
    public const int Width = 200;
    public const int Height = 200;

    private readonly Random _random;

    public bool[,] img = new bool[Height, Width];
    public FigureType currentFigure = FigureType.Undef;

    public int FigureCount
    {
        get => _figureCount;
        set
        {
            if (value is < 1 or > Sample.ClassCount)
                throw new ArgumentOutOfRangeException(nameof(value), "Количество классов должно быть от 1 до 4.");
            _figureCount = value;
        }
    }
    private int _figureCount = Sample.ClassCount;

    /// <summary>Полный диапазон смещения центра; фактическое смещение выбирается из ±половины.</summary>
    public int FigureCenterGitter { get; set; } = 50;
    public int FigureSizeGitter { get; set; } = 50;
    public int FigureSize { get; set; } = 100;

    public GenerateImage(int? seed = null) => _random = seed.HasValue ? new Random(seed.Value) : Random.Shared;

    public void ClearImage() => Array.Clear(img, 0, img.Length);

    public Sample GenerateFigure(FigureType type = FigureType.Undef)
    {
        generate_figure(type);
        var input = new double[Sample.SensorCount];

        for (var y = 0; y < Height; y++)
        for (var x = 0; x < Width; x++)
        {
            if (!img[y, x])
                continue;
            input[y] += 1.0;
            input[Height + x] += 1.0;
        }

        return new Sample(input, Sample.ClassCount, currentFigure);
    }

    public void generate_figure(FigureType type = FigureType.Undef)
    {
        if (type == FigureType.Undef)
            type = (FigureType)_random.Next(FigureCount);
        if ((int)type >= FigureCount || type == FigureType.Undef)
            throw new ArgumentOutOfRangeException(nameof(type), "Выбранный класс не входит в текущий набор классов.");

        ClearImage();
        currentFigure = type;
        switch (type)
        {
            case FigureType.Triangle: create_triangle(); break;
            case FigureType.Rectangle: create_rectangle(); break;
            case FigureType.Circle: create_circle(); break;
            case FigureType.Sinusiod: create_sin(); break;
            default: throw new ArgumentOutOfRangeException(nameof(type));
        }
    }

    public void get_random_figure() => generate_figure();

    public bool create_triangle()
    {
        currentFigure = FigureType.Triangle;
        var (cx, cy, size) = GetGeometry();
        var width = (int)Math.Round(Math.Clamp(size * RandomFactor(0.85, 1.15), 48, 150));
        var height = (int)Math.Round(Math.Clamp(size * RandomFactor(0.72, 1.05), 42, 135));
        var left = ClampX(cx - width / 2);
        var right = ClampX(cx + width / 2);
        var top = ClampY(cy - height / 2);
        var bottom = ClampY(cy + height / 2);
        var apex = ClampX(cx + _random.Next(-Math.Max(2, (int)(width * 0.08)), Math.Max(3, (int)(width * 0.08))));

        DrawLine(left, bottom, apex, top);
        DrawLine(apex, top, right, bottom);
        DrawLine(right, bottom, left, bottom); // обязательное горизонтальное основание
        return true;
    }

    public bool create_rectangle()
    {
        currentFigure = FigureType.Rectangle;
        var (cx, cy, size) = GetGeometry();
        var width = (int)Math.Round(Math.Clamp(size * RandomFactor(0.80, 1.20), 50, 150));
        var height = (int)Math.Round(Math.Clamp(size * RandomFactor(0.75, 1.15), 50, 145));
        var left = ClampX(cx - width / 2);
        var right = ClampX(cx + width / 2);
        var top = ClampY(cy - height / 2);
        var bottom = ClampY(cy + height / 2);

        DrawLine(left, top, right, top);
        DrawLine(right, top, right, bottom);
        DrawLine(right, bottom, left, bottom);
        DrawLine(left, bottom, left, top);
        return true;
    }

    public bool create_circle()
    {
        currentFigure = FigureType.Circle;
        var (cx, cy, size) = GetGeometry();
        var radius = (int)Math.Round(Math.Clamp(size * RandomFactor(0.42, 0.55), 30, 75));
        var previousX = cx + radius;
        var previousY = cy;
        const int steps = 720;
        for (var i = 1; i <= steps; i++)
        {
            var angle = 2.0 * Math.PI * i / steps;
            var x = (int)Math.Round(cx + radius * Math.Cos(angle));
            var y = (int)Math.Round(cy + radius * Math.Sin(angle));
            DrawLine(previousX, previousY, x, y);
            previousX = x;
            previousY = y;
        }
        return true;
    }

    public bool create_sin()
    {
        currentFigure = FigureType.Sinusiod;
        var (cx, cy, size) = GetGeometry();
        var width = (int)Math.Round(Math.Clamp(size * RandomFactor(0.90, 1.25), 75, 155));
        var amplitude = Math.Clamp(size * RandomFactor(0.22, 0.34), 18, 48);
        var left = ClampX(cx - width / 2);
        var right = ClampX(cx + width / 2);
        var frequency = RandomFactor(0.17, 0.25); // близко к частоте исходного генератора из задания
        var phase = RandomFactor(0.0, Math.PI * 2.0);

        var previousX = left;
        var previousY = ClampY((int)Math.Round(cy + amplitude * Math.Sin(phase)));
        for (var x = left + 1; x <= right; x++)
        {
            var y = ClampY((int)Math.Round(cy + amplitude * Math.Sin(frequency * (x - left) + phase)));
            DrawLine(previousX, previousY, x, y);
            previousX = x;
            previousY = y;
        }
        return true;
    }

    private (int X, int Y, int Size) GetGeometry()
    {
        var halfShift = Math.Max(0, FigureCenterGitter / 2);
        var cx = 100 + NextSymmetric(halfShift);
        var cy = 100 + NextSymmetric(halfShift);
        var halfSizeJitter = Math.Max(0, FigureSizeGitter / 2);
        var size = Math.Clamp(FigureSize + NextSymmetric(halfSizeJitter), 55, 145);
        cx = Math.Clamp(cx, 30, 170);
        cy = Math.Clamp(cy, 30, 170);
        return (cx, cy, size);
    }

    private int NextSymmetric(int amount) => amount == 0 ? 0 : _random.Next(-amount, amount + 1);
    private double RandomFactor(double min, double max) => min + _random.NextDouble() * (max - min);
    private static int ClampX(int x) => Math.Clamp(x, 2, Width - 3);
    private static int ClampY(int y) => Math.Clamp(y, 2, Height - 3);

    /// <summary>Алгоритм Брезенхэма; координаты за границами холста безопасно отбрасываются.</summary>
    private void DrawLine(int x0, int y0, int x1, int y1)
    {
        var dx = Math.Abs(x1 - x0);
        var sx = x0 < x1 ? 1 : -1;
        var dy = -Math.Abs(y1 - y0);
        var sy = y0 < y1 ? 1 : -1;
        var error = dx + dy;

        while (true)
        {
            if ((uint)x0 < Width && (uint)y0 < Height)
                img[y0, x0] = true;
            if (x0 == x1 && y0 == y1)
                break;
            var twiceError = 2 * error;
            if (twiceError >= dy)
            {
                error += dy;
                x0 += sx;
            }
            if (twiceError <= dx)
            {
                error += dx;
                y0 += sy;
            }
        }
    }
}
