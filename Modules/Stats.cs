using MathNet.Numerics.Statistics;

namespace BinaryClassification.Modules;

public static class Stats
{
    public static (double Min, double Max, double Mean, double Std, double Median,
                   double IQR, double Q10, double Q90)
        Describe(IEnumerable<double> xs)
    {
        var data = xs.Where(d => !double.IsNaN(d) && !double.IsInfinity(d)).ToArray();
        if (data.Length == 0)
            return (double.NaN, double.NaN, double.NaN, double.NaN, double.NaN,
                    double.NaN, double.NaN, double.NaN);

        Array.Sort(data);
        var min = data.First();
        var max = data.Last();
        var mean = Statistics.Mean(data);
        var std = Statistics.StandardDeviation(data);
        var median = Statistics.Median(data);
        var q1 = Statistics.LowerQuartile(data);
        var q3 = Statistics.UpperQuartile(data);
        var iqr = q3 - q1;
        var q10 = Statistics.QuantileCustom(data, 0.1, QuantileDefinition.R7);
        var q90 = Statistics.QuantileCustom(data, 0.9, QuantileDefinition.R7);
        return (min, max, mean, std, median, iqr, q10, q90);
    }

    public static double Pearson(IEnumerable<double> xs, IEnumerable<double> ys)
        => Correlation.Pearson(xs.ToArray(), ys.ToArray());

    public static (double A, double B) SimpleLinearRegression(IEnumerable<double> xs, IEnumerable<double> ys)
    {
        var x = xs.ToArray();
        var y = ys.ToArray();
        var lr = MathNet.Numerics.LinearRegression.SimpleRegression.Fit(x, y);
        return (lr.Item2, lr.Item1); // (a, b) dla y = a*x + b
    }
}
