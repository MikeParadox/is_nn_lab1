using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace NeuralShapes.App.Views;

/// <summary>Простая отрисовка бинарной матрицы 200x200 средствами Avalonia.</summary>
public sealed class FigureCanvas : Control
{
    private static readonly IBrush BackgroundBrush = new SolidColorBrush(Color.Parse("#FFFFFF"));
    private static readonly IBrush PixelBrush = new SolidColorBrush(Color.Parse("#172033"));
    private static readonly IPen GridPen = new Pen(new SolidColorBrush(Color.Parse("#E8ECF2")), 1);

    public bool[,]? Pixels { get; set; }

    public override void Render(DrawingContext context)
    {
        base.Render(context);
        var bounds = new Rect(Bounds.Size);
        context.FillRectangle(BackgroundBrush, bounds);

        var side = Math.Min(Bounds.Width, Bounds.Height);
        if (side <= 0)
            return;

        var scaleX = side / 200.0;
        var scaleY = side / 200.0;
        var offsetX = (Bounds.Width - side) / 2.0;
        var offsetY = (Bounds.Height - side) / 2.0;

        // Ненавязчивая сетка 10x10 помогает оценивать смещение и масштаб фигуры.
        for (var i = 0; i <= 200; i += 20)
        {
            var x = offsetX + i * scaleX;
            var y = offsetY + i * scaleY;
            context.DrawLine(GridPen, new Point(x, offsetY), new Point(x, offsetY + side));
            context.DrawLine(GridPen, new Point(offsetX, y), new Point(offsetX + side, y));
        }

        if (Pixels is null)
            return;

        for (var y = 0; y < 200; y++)
        for (var x = 0; x < 200; x++)
        {
            if (!Pixels[y, x])
                continue;

            context.FillRectangle(
                PixelBrush,
                new Rect(offsetX + x * scaleX, offsetY + y * scaleY,
                    Math.Max(1.0, scaleX + 0.1), Math.Max(1.0, scaleY + 0.1)));
        }
    }
}
