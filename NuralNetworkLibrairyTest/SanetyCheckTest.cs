using static System.Runtime.InteropServices.JavaScript.JSType;

namespace NuralNetworkLibrairyTest
{
    // Alias pour la matrice de MathNet
    using mnMatrix = MathNet.Numerics.LinearAlgebra.Matrix<double>;
    [TestClass]
    public sealed class SanetyCheckTest
    {
        [TestMethod]
        public void NeurealNetwokConstructor()
        {
            var dims = new List<int>() { 4096, 24, 24, 1 };
            var NN = new NeuralNetworkLibrary.NeuralNetworkNLayers(dims);
            Assert.IsNotNull(NN);

            // Le nombre de couches L est le nombre de W / b(dims.Count - 1)
            Assert.AreEqual(3, NN.LayersCount);

            // Couche 1 (W[0], b[0]) : 24 (sortie) x 4096 (entrée)
            Assert.AreEqual(24, NN.W[0].RowCount);
            Assert.AreEqual(4096, NN.W[0].ColumnCount);
            Assert.AreEqual(24, NN.b[0].RowCount);
            Assert.AreEqual(1, NN.b[0].ColumnCount); // Biais : (N_current, 1)

            // Couche 2 (W[1], b[1]) : 24 x 24
            Assert.AreEqual(24, NN.W[1].RowCount);
            Assert.AreEqual(24, NN.W[1].ColumnCount);

            // Couche 3 (W[2], b[2]) : 1 x 24
            Assert.AreEqual(1, NN.W[2].RowCount);
            Assert.AreEqual(24, NN.W[2].ColumnCount);
        }

        [TestMethod]
        public void Forward_Propagation_Dimensions()
        {
            var dims = new List<int>() { 4096, 24, 24, 1 };
            var NN = new NeuralNetworkLibrary.NeuralNetworkNLayers(dims);

            // Jeu de données d'exemple : 4096 features, 5 échantillons
            mnMatrix X_sample = mnMatrix.Build.Random(4096, 5);
            mnMatrix Y_sample = mnMatrix.Build.Random(1, 5).Map(v => v > 0.5 ? 1.0 : 0.0); // Labels binaires

            // M = 5 échantillons
            (var A, var Z) = NN.Forward_propagation(X_sample);

            // Vérification des Activations (A) et Z : (N_l, M)

            // Couche 1 (l=0) : (24, 5)
            Assert.AreEqual(24, A[0].RowCount);
            Assert.AreEqual(5, A[0].ColumnCount);

            // Couche 2 (l=1) : (24, 5)
            Assert.AreEqual(24, A[1].RowCount);
            Assert.AreEqual(5, A[1].ColumnCount);

            // Couche 3 (l=2, sortie) : (1, 5)
            Assert.AreEqual(1, A[2].RowCount);
            Assert.AreEqual(5, A[2].ColumnCount);
        }

        [TestMethod]
        public void Back_Propagation_Dimensions()
        {
            var dims = new List<int>() { 4096, 24, 24, 1 };
            var NN = new NeuralNetworkLibrary.NeuralNetworkNLayers(dims);

            // Jeu de données d'exemple : 4096 features, 5 échantillons
            mnMatrix X_sample = mnMatrix.Build.Random(4096, 5);
            mnMatrix Y_sample = mnMatrix.Build.Random(1, 5).Map(v => v > 0.5 ? 1.0 : 0.0); // Labels binaires

            // 1. Propagation avant pour obtenir les caches
            (var A, var Z) = NN.Forward_propagation(X_sample);

            // 2. Rétropropagation
            (var dW, var db) = NN.Back_propagation(A, X_sample, Y_sample, Z);

            // Vérification que les gradients dW/db ont les mêmes dimensions que W/b

            // dW[0] (Couche 1) doit être (24, 4096)
            Assert.AreEqual(NN.W[0].RowCount, dW[0].RowCount);
            Assert.AreEqual(NN.W[0].ColumnCount, dW[0].ColumnCount);

            // dW[2] (Couche 3) doit être (1, 24)
            Assert.AreEqual(NN.W[2].RowCount, dW[2].RowCount);
            Assert.AreEqual(NN.W[2].ColumnCount, dW[2].ColumnCount);

            // db[l] (toutes couches) doit être (N_current, 1)
            Assert.AreEqual(NN.b[1].RowCount, db[1].RowCount); // 24
            Assert.AreEqual(NN.b[1].ColumnCount, db[1].ColumnCount); // 1
        }
    }
}
