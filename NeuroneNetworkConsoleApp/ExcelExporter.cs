using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNetworkConsoleApp
{
    using MathNet.Numerics.LinearAlgebra;
    using OfficeOpenXml; // Nécessaire pour EPPlus
    using OfficeOpenXml.Drawing.Chart;
    using System.Collections.Generic;
    using System.ComponentModel;
    using System.Data;
    using System.Drawing;
    using System.IO;
    using System.Linq;
    // Alias
    using mnMatrix = MathNet.Numerics.LinearAlgebra.Matrix<double>;

    public static class ExcelExporter
    {
        // Définir la licence EPPlus si vous utilisez la version 5+ (pour un usage non commercial)
        static ExcelExporter()
        {
            ExcelPackage.License.SetNonCommercialPersonal("AYRAL");
        }

        public static void ExportPerceptronResults(
            string filePath,
            List<double> lossHistory,
            mnMatrix X,
            mnMatrix y_true,
            mnMatrix y_pred,
            mnMatrix new_items, 
            mnMatrix new_predictions)
        {
            var file = new FileInfo(filePath);

            if (file.Exists)
            {
                try
                {
                    file.Delete();
                    System.Console.WriteLine($"Ancien fichier {filePath} supprimé.");
                }
                catch (IOException ex)
                {
                    System.Console.WriteLine($"Erreur lors de la suppression du fichier : {ex.Message}");
                    // Si le fichier est ouvert, EPPlus lèvera de toute façon une exception à l'enregistrement.
                }
            }
            using (var package = new ExcelPackage(file))
            {
                // --- Onglet 1 : Historique de la Perte ---
                CreateLossHistorySheet(package, lossHistory);

                // --- Onglet 2 : Données et Prédictions ---
                CreateDataPredictionSheet(package, X, y_true, y_pred);

                // --- Onglet 3 : Nouvelles Prédictions (Nouveau) ---
                CreateNewPredictionsSheet(package, new_items, new_predictions);
                // Sauvegarde du fichier
                package.Save();
            }

            System.Console.WriteLine($"\nFichier Excel exporté avec succès : {filePath}");
        }

        private static void CreateLossHistorySheet(ExcelPackage package, List<double> lossHistory)
        {
            var ws = package.Workbook.Worksheets.Add("Historique de Perte");

            // Entêtes
            ws.Cells[1, 1].Value = "Itération (Epoch)";
            ws.Cells[1, 2].Value = "Log Loss";

            // Écriture des données
            for (int i = 0; i < lossHistory.Count; i++)
            {
                ws.Cells[i + 2, 1].Value = i + 1; // Itération
                ws.Cells[i + 2, 2].Value = lossHistory[i]; // Perte
            }

            // Création d'un graphique (Optionnel)
            var chart = ws.Drawings.AddChart("LossChart", OfficeOpenXml.Drawing.Chart.eChartType.Line);
            chart.SetPosition(1, 0, 3, 0); // Positionnement (ligne 3)
            chart.SetSize(600, 300);

            // Définir la série de données
            var series = chart.Series.Add(ws.Cells[2, 2, lossHistory.Count + 1, 2], ws.Cells[2, 1, lossHistory.Count + 1, 1]);
            chart.Title.Text = "Convergence de la Log Loss";
            chart.XAxis.Title.Text = "Itération";
            chart.YAxis.Title.Text = "Perte";

            ws.Cells[ws.Dimension.Address].AutoFitColumns(); // Ajuster la largeur des colonnes
        }

        private static void CreateDataPredictionSheet(ExcelPackage package, mnMatrix X, mnMatrix y_true, mnMatrix y_pred)
        {
            var ws = package.Workbook.Worksheets.Add("Données et Prédictions");

            // Entêtes
            ws.Cells[1, 1].Value = "X1";
            ws.Cells[1, 2].Value = "X2";
            ws.Cells[1, 3].Value = "Vraie Classe (Y_true)";
            ws.Cells[1, 4].Value = "Prediction (Y_pred)";
            ws.Cells[1, 5].Value = "Statut";

            int rowCount = X.RowCount;
            int row0 = 2; // Index de ligne pour la classe 0 (col F, G)
            int row1 = 2; // Index de ligne pour la classe 1 (col H, I)
            for (int i = 0; i < rowCount; i++)
            {
                int row = i + 2;

                // X1, X2
                ws.Cells[row, 1].Value = X[i, 0];
                ws.Cells[row, 2].Value = X[i, 1];

                // Y_true, Y_pred
                double trueValue = y_true[i, 0];
                double predValue = y_pred[i, 0];
                ws.Cells[row, 3].Value = trueValue;
                ws.Cells[row, 4].Value = predValue;

                // Statut de la classification
                string status = (trueValue == predValue) ? "Correct" : "Erreur";
                ws.Cells[row, 5].Value = status;

                // Mise en évidence des erreurs
                if (status == "Erreur")
                {
                    ws.Cells[row, 5].Style.Font.Color.SetColor(Color.Red);
                }
                // Remplissage des colonnes temporaires pour le graphique
                if (trueValue == 0.0)
                {
                    ws.Cells[row0, 6].Value = X[i, 0];
                    ws.Cells[row0, 7].Value = X[i, 1];
                    row0++;
                }
                else // trueValue == 1.0
                {
                    ws.Cells[row1, 8].Value = X[i, 0];
                    ws.Cells[row1, 9].Value = X[i, 1];
                    row1++;
                }
            }

            // --- Création du graphique Scatter Plot ---
            var chart = ws.Drawings.AddChart("DataScatterPlot", eChartType.XYScatter);
            chart.SetPosition(1, 10, 0, 0); // Positionner à côté des données (col K)
            chart.SetSize(600, 400);
            chart.Title.Text = "Données d'Entraînement (Vraies Classes)";
            chart.XAxis.Title.Text = "X1";
            chart.YAxis.Title.Text = "X2";

            // Série 0 (Classe 0)
            var series0 = chart.Series.Add(
                ws.Cells[2, 7, row0 - 1, 7], // Valeurs Y (Col G)
                ws.Cells[2, 6, row0 - 1, 6]  // Valeurs X (Col F)
            );
            series0.Header = "Classe 0";

            // Série 1 (Classe 1)
            var series1 = chart.Series.Add(
                ws.Cells[2, 9, row1 - 1, 9], // Valeurs Y (Col I)
                ws.Cells[2, 8, row1 - 1, 8]  // Valeurs X (Col H)
            );
            series1.Header = "Classe 1";

            ws.Cells[ws.Dimension.Address].AutoFitColumns();
        }

        private static void CreateNewPredictionsSheet(ExcelPackage package, mnMatrix new_items, mnMatrix new_predictions)
        {
            var ws = package.Workbook.Worksheets.Add("Nouvelles Prédictions");

            // Entêtes
            ws.Cells[1, 1].Value = "X1 (Nouvelle Donnée)";
            ws.Cells[1, 2].Value = "X2 (Nouvelle Donnée)";
            ws.Cells[1, 3].Value = "Prediction du Modèle";

            int rowCount = new_items.RowCount;
            int rowPred0 = 2; // Index de ligne pour la classe prédite 0 (col D, E)
            int rowPred1 = 2; // Index de ligne pour la classe prédite 1 (col F, G)
            for (int i = 0; i < rowCount; i++)
            {
                int row = i + 2;

                // Coordonnées X1, X2
                ws.Cells[row, 1].Value = new_items[i, 0];
                ws.Cells[row, 2].Value = new_items[i, 1];
                // Prediction
                double predValue = new_predictions[i, 0];
                ws.Cells[row, 3].Value = predValue;

                // Remplissage des colonnes temporaires pour le graphique
                if (predValue == 0.0)
                {
                    ws.Cells[rowPred0, 4].Value = new_items[i, 0];
                    ws.Cells[rowPred0, 5].Value = new_items[i, 1];
                    rowPred0++;
                }
                else // predValue == 1.0
                {
                    ws.Cells[rowPred1, 6].Value = new_items[i, 0];
                    ws.Cells[rowPred1, 7].Value = new_items[i, 1];
                    rowPred1++;
                }
            }
            // --- Création du graphique Scatter Plot pour les nouvelles données ---
            var chart = ws.Drawings.AddChart("NewDataScatterPlot", eChartType.XYScatter);
            chart.SetPosition(1, 8, 0, 0); // Positionner à côté des données (col I)
            chart.SetSize(600, 400);
            chart.Title.Text = "Nouvelles Données Classées (Prédictions)";
            chart.XAxis.Title.Text = "X1";
            chart.YAxis.Title.Text = "X2";

            // Série 0 (points Prédit 0)
            var series0 = chart.Series.Add(
                ws.Cells[2, 5, rowPred0 - 1, 5], // Valeurs Y (Col E)
                ws.Cells[2, 4, rowPred0 - 1, 4]  // Valeurs X (Col D)
            );
            series0.Header = "Prédit Classe 0";

            // Série 1 (points Prédit 1)
            var series1 = chart.Series.Add(
                ws.Cells[2, 7, rowPred1 - 1, 7], // Valeurs Y (Col G)
                ws.Cells[2, 6, rowPred1 - 1, 6]  // Valeurs X (Col F)
            );
            series1.Header = "Prédit Classe 1";

            ws.Cells[ws.Dimension.Address].AutoFitColumns();
        }
    }
}
