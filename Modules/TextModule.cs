using System.Text.RegularExpressions;
using BinaryClassification.Data;
using CsvHelper;
using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MathNet.Numerics.Statistics;

namespace BinaryClassification.Modules;

public static class TextModule
{
    // Prosta stoplista (PL/EN) – możesz rozbudować
    private static readonly HashSet<string> StopWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "i","oraz","a","w","na","o","do","z","że","to","te","ta","ten","jest","są",
        "the","a","an","and","or","of","to","in","on","for","is","are","was","were"
    };

    private static readonly Regex Tokenizer = new(@"[A-Za-zÀ-ÖØ-öø-ÿ]+", RegexOptions.Compiled);

    public static List<TextRecord> LoadCsv(string path)
    {
        using var reader = new StreamReader(path);
        using var csv = new CsvReader(reader, CultureInfo.InvariantCulture);
        return csv.GetRecords<TextRecord>().ToList();
    }

    public static (int totalWords, int importantWords) CountWords(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return (0, 0);
        var tokens = Tokenizer.Matches(text.ToLowerInvariant()).Select(m => m.Value).ToArray();
        int total = tokens.Length;
        int important = tokens.Count(t => !StopWords.Contains(t));
        return (total, important);
    }

    public static (double[] totalWords, double[] importantWords, bool[] labels)
        ComputeWordStats(IEnumerable<TextRecord> rows)
    {
        var totals = new List<double>();
        var importants = new List<double>();
        var labels = new List<bool>();
        foreach (var r in rows)
        {
            var (t, imp) = CountWords(r.Text);
            totals.Add(t);
            importants.Add(imp);
            labels.Add(r.Label);
        }
        return (totals.ToArray(), importants.ToArray(), labels.ToArray());
    }

    // ===== ML.NET: featuryzacja (TF-IDF) + klasyfikator binarny ====
    private sealed class ModelInput
    {
        [LoadColumn(0)]
        public string Text { get; set; } = "";

        [LoadColumn(1)]
        public bool Label { get; set; }
    }

    private sealed class ModelOutput
    {
        [ColumnName("PredictedLabel")] public bool PredictedLabel { get; set; }
        public float Score { get; set; }
        public float Probability { get; set; }
    }

    public static void TrainEvaluateSave(string trainCsv, string modelPath)
    {
        var ml = new MLContext(seed: 123);

        // 1) Wczytaj CSV do pamięci (bez TextLoader)
        List<ModelInput> rows;
        using (var reader = new StreamReader(trainCsv))
        using (var csv = new CsvReader(reader, CultureInfo.InvariantCulture))
            rows = csv.GetRecords<ModelInput>().ToList();

        if (rows.Count == 0)
            throw new InvalidOperationException("Brak rekordów w pliku CSV.");

        // 2) Zbuduj IDataView z kolekcji + przetasuj deterministycznie
        var dv = ml.Data.LoadFromEnumerable(rows);
        var shuffled = ml.Data.ShuffleRows(dv, seed: 123);

        // 3) Train/Test split w pamięci (bez file-shufflera)
        var split = ml.Data.TrainTestSplit(shuffled, testFraction: 0.5);

        // 4) Pipeline: TF-IDF + klasyfikator
        var pipeline = ml.Transforms.Text.FeaturizeText("Features", nameof(ModelInput.Text))
            .AppendCacheCheckpoint(ml) // materializacja cech (stabilniej i szybciej)
            .Append(ml.BinaryClassification.Trainers.SdcaLogisticRegression());

        // 5) Trening
        var model = pipeline.Fit(split.TrainSet);

        // 6) Ewaluacja
        var pred = model.Transform(split.TestSet);
        // jeśli w zbiorze testowym nie ma klasy true/false, AUC może być NaN
        var metrics = ml.BinaryClassification.Evaluate(pred);
        if (double.IsNaN(metrics.AreaUnderRocCurve))
            Console.WriteLine("⚠️  Brak klasy pozytywnej w zbiorze testowym – AUC pominięte.");

        Console.WriteLine($"Accuracy: {metrics.Accuracy:F3}  AUC: {metrics.AreaUnderRocCurve:F3}  F1: {metrics.F1Score:F3}");
        Console.WriteLine("Confusion matrix:");
        Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

        // 7) Zapis modelu
        ml.Model.Save(model, split.TrainSet.Schema, modelPath);
        Console.WriteLine($"Model zapisany: {modelPath}");
    }

    public static void Predict(string modelPath, IEnumerable<string> texts)
    {
        var ml = new MLContext();
        using var fs = File.OpenRead(modelPath);
        var model = ml.Model.Load(fs, out _);
        var engine = ml.Model.CreatePredictionEngine<ModelInput, ModelOutput>(model);

        foreach (var t in texts)
        {
            var res = engine.Predict(new ModelInput { Text = t });
            Console.WriteLine($"[{res.Probability:F2}] {(res.PredictedLabel ? "CLASS=1" : "CLASS=0")}  :: {t}");
        }
    }

    public static void PrintDesc(string name, (double Min, double Max, double Mean, double Std, double Median, double IQR, double Q10, double Q90) d)
    {
        Console.WriteLine($"{name}: min={d.Min}, max={d.Max}, średnia={d.Mean}, odchylenie std={d.Std}, mediana={d.Median}, IQR={d.IQR}, kwantyl(0.1)={d.Q10}, kwantyl(0.9)={d.Q90}");
    }
}
