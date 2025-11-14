using BinaryClassification.Modules;

Console.OutputEncoding = System.Text.Encoding.UTF8;

string projectRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
string dataDir = Path.Combine(projectRoot, "assets");
Directory.CreateDirectory(Path.Combine(projectRoot, "out"));

while (true)
{
    Console.ForegroundColor = ConsoleColor.Red;
    Console.WriteLine("\n==== MENU ====");
    Console.ForegroundColor = ConsoleColor.Yellow;
    Console.WriteLine("1)  Dane numeryczne / symboliczne");
    Console.ForegroundColor = ConsoleColor.Gray;
    Console.WriteLine("    → Czyszczenie, statystyki opisowe, korelacja Pearsona, regresja, wykresy\n");

    Console.ForegroundColor = ConsoleColor.Yellow;
    Console.WriteLine("2)  Dane tekstowe");
    Console.ForegroundColor = ConsoleColor.Gray;
    Console.WriteLine("    → Tokenizacja, usuwanie stop-słów, statystyki, korelacja, regresja, wizualizacja\n");

    Console.ForegroundColor = ConsoleColor.Yellow;
    Console.WriteLine("3)  Obrazy");
    Console.ForegroundColor = ConsoleColor.Gray;
    Console.WriteLine("    → Czyszczenie, zliczanie klas, augmentacja, wykresy liczebności\n");
    Console.ForegroundColor = ConsoleColor.Yellow;
    Console.WriteLine("0) Exit");
    Console.ForegroundColor = ConsoleColor.Magenta;
    Console.Write("\nOpcja: ");
    var ch = Console.ReadLine();


    Console.ForegroundColor = ConsoleColor.Cyan;
    Console.WriteLine("==================================================================");
    switch (ch)
    {
        case "1":
            {
                string csv = Path.Combine(dataDir, "numeric.csv");
                var rows = NumericModule.LoadCsv(csv);
                var report = NumericModule.CleanAndImpute(rows, (0, 1000), (0, 1000), NumericModule.ImputeMode.Mean);
              
                Console.WriteLine($"[Czyszczenie] Missing F3: {report.missingF3}, OutOfRange F1: {report.outOfRangeF1}, OutOfRange F2: {report.outOfRangeF2}");

                var f1 = rows.Select(r => (double)r.Feature1).ToArray();
                var f2 = rows.Select(r => (double)r.Feature2).ToArray();
                var f3 = rows.Select(r => (double)(r.Feature3Nullable ?? 0)).ToArray();
                var lab = rows.Select(r => (double)r.Label).ToArray();

                var d1 = Stats.Describe(f1);
                var d2 = Stats.Describe(f2);
                var d3 = Stats.Describe(f3);
                Console.WriteLine($"F1: min={d1.Min}, max={d1.Max}, średnia={d1.Mean}, odchylenie std={d1.Std}, mediana={d1.Median}, IQR={d1.IQR}, kwantyl(0.1)={d1.Q10}, kwantyl(0.9)={d1.Q90}");
                Console.WriteLine($"F2: min={d2.Min}, max={d2.Max}, średnia={d2.Mean}, odchylenie std={d2.Std}, mediana={d2.Median}, IQR={d2.IQR}, kwantyl(0.1)={d2.Q10}, kwantyl(0.9)={d2.Q90}");
                Console.WriteLine($"F3: min={d3.Min}, max={d3.Max}, średnia={d3.Mean}, odchylenie std={d3.Std}, mediana={d3.Median}, IQR={d3.IQR}, kwantyl(0.1)={d3.Q10}, kwantyl(0.9)={d3.Q90}");

                Console.WriteLine($"Współczynnik korelacji Pearsona (F1, Label) = {Stats.Pearson(f1, lab):F3}");
                Console.WriteLine($"Współczynnik korelacji Pearsona (F2, Label) = {Stats.Pearson(f2, lab):F3}");
                Console.WriteLine($"Współczynnik korelacji Pearsona (F3, Label) = {Stats.Pearson(f3, lab):F3}");

                var (a1, b1) = Stats.SimpleLinearRegression(f1, lab);
                var (a2, b2) = Stats.SimpleLinearRegression(f2, lab);
                var (a3, b3) = Stats.SimpleLinearRegression(f3, lab);
                Console.WriteLine($"Regresja: Label ≈ {a1:F4}*F1 + {b1:F4}");
                Console.WriteLine($"Regresja: Label ≈ {a2:F4}*F2 + {b2:F4}");
                Console.WriteLine($"Regresja: Label ≈ {a3:F4}*F3 + {b3:F4}");



                Directory.CreateDirectory(Path.Combine(projectRoot, "out", "1"));
                Visualizer.Histogram("Histogram F1", f1, projectRoot + "/out/1/hist_f1.png", bins: 5);
                Visualizer.Histogram("Histogram F2", f2, projectRoot + "/out/1/hist_f2.png", bins: 5);
                Visualizer.Histogram("Histogram F3", f3, projectRoot + "/out/1/hist_f3.png", bins: 5);
                Visualizer.BoxPlot("Boxplot F1/F2/F3", new[] { f1, f2, f3 }, new[] { "F1", "F2", "F3" }, projectRoot + "/out/1/box_num.png");
                Visualizer.ScatterWithRegression("F1 vs Label", f1, lab, (a1, b1), projectRoot + "/out/1/scatter_reg.png");
                Visualizer.ClassCounts("Liczebność klas (Label)", new[] { ("0", rows.Count(r => r.Label == 0)), ("1", rows.Count(r => r.Label != 0)) }, projectRoot + "/out/1/classes_num.png");
                Console.WriteLine("==================================================================");
                Console.ForegroundColor = ConsoleColor.DarkMagenta;
        
                Console.WriteLine("Wykresy zapisane w folderze " + projectRoot + "/out/1");
                break;
            }
        case "2":
            {
                string csv = Path.Combine(dataDir, "text.csv");
                var rows = TextModule.LoadCsv(csv);
                var (tot, imp, labB) = TextModule.ComputeWordStats(rows);
                var descTot = Stats.Describe(tot);
                var descImp = Stats.Describe(imp);
                TextModule.PrintDesc("Wszystkie słowa", descTot);
                TextModule.PrintDesc("Ważne słowa", descImp);

                var labels01 = labB.Select(b => b ? 1.0 : 0.0).ToArray();
                Console.WriteLine($"Współczynnik korelacji Pearsona (totalWords, class) = {Stats.Pearson(tot, labels01):F3}");
                var (a, b) = Stats.SimpleLinearRegression(imp, labels01);
                Console.WriteLine($"Regresja: class≈{a:F4}* liczba_istotnych_słów + {b:F4}");

                Directory.CreateDirectory(Path.Combine(projectRoot, "out", "2"));
                Visualizer.Histogram("Histogram #słowa", tot, projectRoot + "/out/2/hist_words.png");
                Visualizer.Histogram("Histogram #ważne słowa", imp, projectRoot + "/out/2/hist_words_important.png");
                Visualizer.BoxPlot("Boxplot wszystkie/ważne", new[] { tot, imp }, new[] { "total", "important" }, projectRoot + "/out/2/box_words.png");
                Visualizer.ScatterWithRegression("#ważne vs klasa", imp, labels01, (a, b), projectRoot + "/out/2/scatter_text.png");
                var classBars = new[] { ("0", labels01.Count(x => x == 0)), ("1", labels01.Count(x => x == 1)) };
                Visualizer.ClassCounts("Liczebność klas (tekst)", classBars, projectRoot + "/out/2/classes_text.png");

                break;
            }
        case "3":
            {
                string root = Path.Combine(dataDir, "images");
                Directory.CreateDirectory(Path.Combine(projectRoot, "out", "3"));


                // 1) Wczytanie + czyszczenie z raportem
                var items = ImageModule.LoadFromFolders(root);
                var (cleaned, removed) = ImageModule.CleanWithReport(items);
                Console.WriteLine($"[Czyszczenie] Usunięto uszkodzone/nieczytelne pliki: {removed}");

                // 2) Liczebność klas (oryginał) + wykres
                var before = ImageModule.CountPerClass(cleaned);
                Console.WriteLine($"[Statystyka] Liczba klas: {before.Count}, łączna liczba obrazów: {cleaned.Count}");
                foreach (var (cls, count) in before)
                    Console.WriteLine($" - {cls}: {count}");

                Visualizer.ClassCounts("Obrazy – liczebność (przed)", before.Select(b => (b.cls, b.count)).ToArray(), projectRoot + "/out/3/img_counts_before.png");

                // 3) Przykłady: oryginał | augmentacja (po 2 na klasę)
                ImageModule.SaveExamplePairs(projectRoot + "/out/3/examples_before", cleaned, perClass: 2);

                // 4) Augmentacja do nowego katalogu
                ImageModule.AugmentTo("data/images_aug", cleaned, timesPerImage: 2);

                // 5) Liczebność po augmentacji + wykres
                var afterItems = ImageModule.LoadFromFolders(dataDir + "/images_aug");
                var after = ImageModule.CountPerClass(afterItems);
                Console.WriteLine($"[Po augmentacji] Łącznie obrazów: {afterItems.Count}");
                foreach (var (cls, count) in after)
                    Console.WriteLine($" - {cls}: {count}");

                Visualizer.ClassCounts("Obrazy – liczebność (po augmentacji)", after.Select(b => (b.cls, b.count)).ToArray(), projectRoot + "/out/3/img_counts_after.png");

                Console.WriteLine("Zapisano przykłady (oryginał | augmentacja): " + projectRoot +  "out/3/examples_before/");
                Console.WriteLine("Wykresy zapisane w: " + projectRoot + "out/3");
                break;
            }
        case "0": return;
    }
    Console.WriteLine("==================================================================");
}
