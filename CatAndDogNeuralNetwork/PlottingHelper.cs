using ScottPlot;
using System.Collections.Generic;
using System.Linq;

public static class PlottingHelper
{
    public static Plot CreateTrainingHistoryPlot(List<double> lossHistory, List<double> accuracyHistory, string title)
    {
        var plt = new ScottPlot.Plot();

        double[] epochs = Enumerable.Range(1, lossHistory.Count).Select(i => (double)i).ToArray();

        // Définition des couleurs une fois
        ScottPlot.Color lossColor = ScottPlot.Color.FromHex("#C42A2A"); // Rouge
        ScottPlot.Color accuracyColor = ScottPlot.Color.FromHex("#2A7AC4"); // Bleu

        // --- Axe Y Gauche (Loss) ---
        var lossScatter = plt.Add.Scatter(epochs, lossHistory.ToArray());
        lossScatter.LegendText = "Log Loss";
        lossScatter.LineStyle.Color = lossColor;

        plt.Axes.Left.Label.Text = "Log Loss";
        plt.Axes.Left.Label.ForeColor= lossColor; 
        plt.Axes.Left.MajorTickStyle.Color = lossColor;


        // --- Axe Y Droit (Accuracy) ---

        var accuracyScatter = plt.Add.Scatter(epochs, accuracyHistory.ToArray());
        accuracyScatter.LegendText = "Accuracy";
        accuracyScatter.LineStyle.Color = accuracyColor;

        accuracyScatter.Axes.YAxis = plt.Axes.Right;
        plt.Axes.Right.IsVisible = true;

        plt.Axes.Right.Label.Text = "Accuracy";
        plt.Axes.Right.Label.ForeColor = accuracyColor; 
        plt.Axes.Right.MajorTickStyle.Color = accuracyColor;

        // --- Configuration Générale ---
        plt.Title(title);
        plt.Axes.Bottom.Label.Text = "Épocs";
        plt.Axes.Bottom.Label.ForeColor = ScottPlot.Colors.Blue;

        plt.Legend.IsVisible = true;
        plt.SavePng("training_history.png", 800, 600);  

        return plt;
    }
}