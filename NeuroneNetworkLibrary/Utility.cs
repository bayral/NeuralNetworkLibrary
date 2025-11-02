using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNetworkLibrary
{
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = MathNet.Numerics.LinearAlgebra.Matrix<double>;
    using mnVector = MathNet.Numerics.LinearAlgebra.Vector<double>;

    public static class Utility
    {

        /// <summary>
        /// Calcule la précision du modèle en comparant les prédictions aux vraies étiquettes.
        /// </summary>
        /// <param name="y_pred">La matrice des prédictions (résultat de Predict).</param>
        /// <param name="y_true">La matrice des vraies étiquettes (y).</param>
        /// <returns>La précision sous forme de double (entre 0.0 et 1.0).</returns>
        public static double CalculateAccuracy(mnMatrix y_pred, mnMatrix y_true)
        {
            // 1. Vérifie si les dimensions correspondent
            if (y_pred.RowCount != y_true.RowCount)
            {
                throw new ArgumentException("Les matrices de prédictions et d'étiquettes doivent avoir le même nombre de lignes.");
            }

            int correctPredictions = 0;
            int totalSamples = y_true.RowCount;

            // 2. Compare chaque élément
            for (int i = 0; i < totalSamples; i++)
            {
                // On compare les valeurs de chaque ligne (les deux sont des matrices 1-colonne)
                if (y_pred[i, 0] == y_true[i, 0])
                {
                    correctPredictions++;
                }
            }

            // 3. Retourne le ratio
            return (double)correctPredictions / totalSamples;
        }
 

        /// <summary>
        /// Calcule la précision du modèle en comparant les prédictions aux vraies étiquettes.
        /// </summary>
        /// <param name="y_pred">La matrice des prédictions (résultat de Predict).</param>
        /// <param name="y_true">La matrice des vraies étiquettes (y).</param>
        /// <returns>La précision sous forme de double (entre 0.0 et 1.0).</returns>
        public static double CalculateAccuracyColumns(mnMatrix y_pred, mnMatrix y_true)
        {
            // 1. Vérifie si les dimensions correspondent
            if (y_pred.ColumnCount  != y_true.ColumnCount)
            {
                throw new ArgumentException("Les matrices de prédictions et d'étiquettes doivent avoir le même nombre de colonnes.");
            }

            int correctPredictions = 0;
            int totalSamples = y_true.ColumnCount;

            // 2. Compare chaque élément
            for (int i = 0; i < totalSamples; i++)
            {
                // On compare les valeurs de chaque colonnes (les deux sont des matrices 1-colonne)
                if (y_pred[0, i] == y_true[0, i])
                {
                    correctPredictions++;
                }
            }

            // 3. Retourne le ratio
            return (double)correctPredictions / totalSamples;
        }
    }
}
