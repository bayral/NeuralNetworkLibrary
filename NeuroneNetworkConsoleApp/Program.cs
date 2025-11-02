using MathNet.Numerics.LinearAlgebra;
using NeuralNetworkLibrary;

namespace NeuralNetworkConsoleApp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            // Équivalent de l'import et de la génération de données
            // Équivalent à: X, y = make_blobs(n_samples=100, n_features=2, centers=2, random_state=0)          

            int nSamples = 100;
            int nFeatures = 2;
            int nCenters = 2;
            int seed = 0;
            var DataGenerator = new DataGenerator(nFeatures, nCenters, seed);

            (Matrix<double> X, Matrix<double> y) = DataGenerator.MakeBlobsAndDebug(nSamples);

            double learningRate = 0.1;
            int epochs = 2000; // Utilisons 1000 itérations pour une bonne convergence

            Console.WriteLine("--- Démarrage de l'entraînement du Perceptron ---");

            // 1. La création et l'initialisation se font en une seule ligne :
            var perceptron = new Perceptron(X);

            // 2. Entraînement de l'instance
            List<double> lossHistory = perceptron.Train(X, y, learningRate, epochs);

            Console.WriteLine("\n--- Entraînement terminé ---");
            Console.WriteLine($"Perte Finale: {lossHistory[^1]:F5}"); // ^1 est le dernier élément en C# 8+
            Console.WriteLine($"Poids finaux W:\n{perceptron.W}");
            Console.WriteLine($"Biais final b:\n{perceptron.b}");

            (var y_pred, var train_confidence) = perceptron.Predict(X);

            Console.WriteLine($"\nQuelques prédictions sur les données d'entraînement:");
            for (int i = 0; i < 5; i++)
            {
                Console.WriteLine($"Échantillon {i + 1}: Vrai: {y[i, 0]}, Prédit: {y_pred[i, 0]}");
            }

            var accurency = Utility.CalculateAccuracy(y_pred, y);
            Console.WriteLine($"\nExactitude sur les données d'entraînement: {accurency * 100:F2}%");

            var new_items = DataGenerator.GenerateTestPoints(100);

            (var new_predictions, var new_confidence) = perceptron.Predict(new_items);
            Console.WriteLine($"\nPrédictions sur de nouvelles données:");
            for (int i = 0; i < new_items.RowCount; i++)
            {
                Console.WriteLine($"Données: [{new_items[i, 0]}, {new_items[i, 1]}] => Prédit: {new_predictions[i, 0]} à {new_confidence[i, 0]}");
            }

            // Exportation des résultats vers un fichier Excel
            string filePath = Path.Combine(Environment.CurrentDirectory, "Perceptron_Results.xlsx");
            ExcelExporter.ExportPerceptronResults(filePath, lossHistory, X, y, y_pred, new_items, new_predictions);
        }
    }
}
