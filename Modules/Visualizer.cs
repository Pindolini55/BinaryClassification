using ScottPlot;
using MathNet.Numerics.Statistics;
using System.Linq;

namespace BinaryClassification.Modules;

public static class Visualizer
{
    public static void Histogram(string title, double[] data, string outPng, int bins = 30)
    {
        var clean = data.Where(d => !double.IsNaN(d) && !double.IsInfinity(d)).ToArray();
        if (clean.Length == 0)
            return;

        double min = clean.Min();
        double max = clean.Max();
        if (max == min) { max = min + 1; }

        double binWidth = (max - min) / bins;
        double[] edges = Enumerable.Range(0, bins + 1).Select(i => min + i * binWidth).ToArray();
        int[] counts = new int[bins];

        foreach (var v in clean)
        {
            int idx = (int)((v - min) / binWidth);
            if (idx == bins) idx--; // wartości == max do ostatniego koszyka
            counts[idx]++;
        }

        double[] centers = Enumerable.Range(0, bins)
                                     .Select(i => (edges[i] + edges[i + 1]) / 2.0).ToArray();
        double[] countsD = counts.Select(c => (double)c).ToArray();

        var plt = new ScottPlot.Plot();
        plt.Title(title);
        plt.Axes.Bottom.Label.Text = "Wartość";
        plt.Axes.Left.Label.Text = "Liczebność";
        plt.Add.Bars(centers, countsD);

        plt.SavePng(outPng, 900, 600);
    }

    public static void BoxPlot(string title, double[][] series, string[] labels, string outPng)
    {
        var plt = new ScottPlot.Plot();

        for (int i = 0; i < series.Length; i++)
        {
            var s = series[i].Where(v => !double.IsNaN(v) && !double.IsInfinity(v)).OrderBy(v => v).ToArray();
            if (s.Length == 0) continue;

            double q1 = Statistics.LowerQuartile(s);
            double q3 = Statistics.UpperQuartile(s);
            double med = Statistics.Median(s);
            double min = s.First();
            double max = s.Last();

            // W 5.x box tworzymy jawnie
            ScottPlot.Box box = new()
            {
                Position = i,
                BoxMin = q1,          // dolna krawędź „pudełka” (Q1)
                BoxMax = q3,          // górna krawędź „pudełka” (Q3)
                BoxMiddle = med,      // mediana
                WhiskerMin = min,     // „wąsy” – min
                WhiskerMax = max      // „wąsy” – max
            };

            plt.Add.Box(box);
        }

        // etykiety osi X
        var xs = Enumerable.Range(0, labels.Length).Select(i => (double)i).ToArray();
        plt.Axes.Bottom.TickGenerator = new ScottPlot.TickGenerators.NumericManual(
            positions: xs,
            labels: labels
        );

        plt.Title(title);
        plt.SavePng(outPng, 900, 600);
    }

    public static void ClassCounts(string title, (string label, int count)[] bars, string outPng)
    {
        var plt = new ScottPlot.Plot();

        double[] xs = Enumerable.Range(0, bars.Length).Select(i => (double)i).ToArray();
        double[] ys = bars.Select(b => (double)b.count).ToArray();

        plt.Add.Bars(xs, ys);
        plt.Axes.Bottom.TickGenerator = new ScottPlot.TickGenerators.NumericManual(
            positions: xs,
            labels: bars.Select(b => b.label).ToArray()
        );

        plt.Title(title);
        plt.Axes.Left.Label.Text = "Liczebność";
        plt.SavePng(outPng, 900, 600);
    }

    public static void ScatterWithRegression(string title, double[] xs, double[] ys, (double A, double B) line, string outPng)
    {
        var x = xs.Where(v => !double.IsNaN(v) && !double.IsInfinity(v)).ToArray();
        var y = ys.Where(v => !double.IsNaN(v) && !double.IsInfinity(v)).ToArray();
        if (x.Length == 0 || y.Length == 0) return;

        var plt = new ScottPlot.Plot();

        var scat = plt.Add.Scatter(x, y);
        scat.MarkerSize = 4;

        var xMin = x.Min();
        var xMax = x.Max();
        double[] lx = new[] { xMin, xMax };
        double[] ly = lx.Select(xx => line.A * xx + line.B).ToArray();
        var linePlot = plt.Add.Scatter(lx, ly);
        linePlot.LineWidth = 2;
        linePlot.MarkerSize = 0;

        plt.Title(title);
        plt.Axes.Bottom.Label.Text = "X";
        plt.Axes.Left.Label.Text = "Y";
        plt.SavePng(outPng, 900, 600);
    }
}
