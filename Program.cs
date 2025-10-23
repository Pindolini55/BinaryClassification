using BinaryClassification.Modules;

Console.OutputEncoding = System.Text.Encoding.UTF8;

while (true)
{
    Console.WriteLine("\n== MENU ==");
    Console.WriteLine("1) I: Num/Symbolic – clean + stats + corr + regression + plots");
    Console.WriteLine("2) II: Text – preprocessing + stats + Pearson + regression + plots + train");
    Console.WriteLine("3) II: Text – predict with saved model");
    Console.WriteLine("4) III: Images – clean count + augment + count + example plots");
    Console.WriteLine("0) Exit");
    Console.Write("Choose: ");
    var ch = Console.ReadLine();

    switch (ch)
    {
        case "1":
            {
                // --- Demo: dane numeryczne/symboliczne ---
                string csv = "data/numeric.csv";
                var rows = NumericModule.LoadCsv(csv);
                NumericModule.CleanAndImpute(rows, (0, 1_000), (0, 1_000)); // przykładowe zakresy

                var f1 = rows.Select(r => (double)r.Feature1).ToArray();
                var f2 = rows.Select(r => (double)r.Feature2).ToArray();
                var f3 = rows.Select(r => (double)(r.Feature3Nullable ?? 0)).ToArray();
                var lab = rows.Select(r => (double)r.Label).ToArray();

                var d1 = Stats.Describe(f1);
                Console.WriteLine($"F1: min={d1.Min}, max={d1.Max}, mean={d1.Mean}, std={d1.Std}, median={d1.Median}, IQR={d1.IQR}, q10={d1.Q10}, q90={d1.Q90}");

                double corr = Stats.Pearson(f1, lab);
                Console.WriteLine($"Pearson(F1, Label) = {corr:F3}");

                var (a, b) = Stats.SimpleLinearRegression(f1, lab);
                Console.WriteLine($"Regresja: Label ≈ {a:F4}*F1 + {b:F4}");

                Visualizer.Histogram("Histogram F1", f1, "out/hist_f1.png");
                Visualizer.BoxPlot("Boxplot F1/F2/F3", new[] { f1, f2, f3 }, new[] { "F1", "F2", "F3" }, "out/box_num.png");
                Visualizer.ScatterWithRegression("F1 vs Label", f1, lab, (a, b), "out/scatter_reg.png");
                Visualizer.ClassCounts("Liczebność klas (Label)", new[] { ("0", rows.Count(r => r.Label == 0)), ("1", rows.Count(r => r.Label != 0)) }, "out/classes_num.png");
                Console.WriteLine("Wykresy zapisane w folderze out/");
                break;
            }
        case "2":
            {
                // --- Demo: tekst – trening/eval + statystyki słów ---
                string csv = "data/text.csv"; // kolumny: Text,Label
                var rows = TextModule.LoadCsv(csv);
                var (tot, imp, labB) = TextModule.ComputeWordStats(rows);
                var descTot = Stats.Describe(tot);
                var descImp = Stats.Describe(imp);
                Console.WriteLine($"Total words: mean={descTot.Mean:F2}, IQR={descTot.IQR:F2}");
                Console.WriteLine($"Important words: mean={descImp.Mean:F2}, IQR={descImp.IQR:F2}");

                var labels01 = labB.Select(b => b ? 1.0 : 0.0).ToArray();
                Console.WriteLine($"Pearson(totalWords, class) = {Stats.Pearson(tot, labels01):F3}");
                var (a, b) = Stats.SimpleLinearRegression(imp, labels01);
                Console.WriteLine($"Regresja: class≈{a:F4}*importantWords + {b:F4}");

                Directory.CreateDirectory("out");
                Visualizer.Histogram("Histogram #words", tot, "out/hist_words.png");
                Visualizer.BoxPlot("Boxplot total/important", new[] { tot, imp }, new[] { "total", "important" }, "out/box_words.png");
                Visualizer.ScatterWithRegression("#important vs class", imp, labels01, (a, b), "out/scatter_text.png");
                var classBars = new[] { ("0", labels01.Count(x => x == 0)), ("1", labels01.Count(x => x == 1)) };
                Visualizer.ClassCounts("Liczebność klas (tekst)", classBars, "out/classes_text.png");

                // Trening modelu
                TextModule.TrainEvaluateSave(csv, "out/text_model.zip");
                break;
            }
        case "3":
            {
                // Predykcje
                TextModule.Predict("out/text_model.zip", new[]{
                    "I love this product, it works great!",
                    "To najgorszy zakup w moim życiu."
                });
                break;
            }
        case "4":
            {
                // --- Demo: obrazy ---
                string root = "data/images"; // root/<class>/*.jpg
                var items = ImageModule.LoadFromFolders(root);
                var cleaned = ImageModule.Clean(items);

                var before = ImageModule.CountPerClass(cleaned);
                Visualizer.ClassCounts("Obrazy – liczebność przed", before.Select(b => (b.cls, b.count)).ToArray(), "out/img_counts_before.png");

                ImageModule.AugmentTo("data/images_aug", cleaned, timesPerImage: 2);
                var after = ImageModule.CountPerClass(ImageModule.LoadFromFolders("data/images_aug"));
                Visualizer.ClassCounts("Obrazy – liczebność po augmentacji", after.Select(b => (b.cls, b.count)).ToArray(), "out/img_counts_after.png");

                Console.WriteLine("Augmentacja zakończona. Przykładowe obrazy w data/images_aug/");
                break;
            }
        case "0": return;
    }
}
