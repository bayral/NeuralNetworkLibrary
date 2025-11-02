using MathNet.Numerics.LinearAlgebra;

namespace NeuralNetworkLibrary
{
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = Matrix<double>;
    using mnVector = Vector<double>;

    // Enumération des choix
    public enum OptimizerType
    {
        SGD,
        Adam,
    }

    public enum OptimizerParameterType
    {
        W, // Poids
        b, // Biais
        Gamma, // Facteur d'échelle BN
        Beta, // Facteur de décalage BN
    }

    /// <summary>
    /// Interface de base pour tous les optimiseurs
    /// </summary>
    public interface IOptimizer
    {
        /// <summary>
        /// Updates the given parameter using the specified gradient and optimizer settings.
        /// La méthode de mise à jour doit prendre le gradient, le paramètre actuel,
        /// et l'index de l'étape de l'entraînement (pour le biais des moments d'Adam)
        /// </summary>
        /// <param name="parameter">The current parameter matrix to be updated.</param>
        /// <param name="gradient">The gradient matrix used to adjust the parameter.</param>
        /// <param name="layerIndex">The index of the layer to which the parameter belongs, used for bias correction in optimization.</param>
        /// <param name="t">The current training step index, used for moment bias correction in the Adam optimizer.</param>
        /// <param name="type">The type of optimizer parameter, indicating how the update should be applied.</param>
        /// <returns>The updated parameter matrix after applying the gradient and optimizer adjustments.</returns>
        mnMatrix Update(mnMatrix parameter, mnMatrix gradient, int layerIndex, int t, OptimizerParameterType type );

        // méthode pour initialiser les variables d'état (V, S pour Adam)
        void InitializeState(int layersCount, List<int> layerSizes);
    }

    /// <summary>
    /// Factory class to create the appropriate IOptimizer instance based on the specified type.
    /// </summary>
    public static class OptimizerFactory
    {
        public static IOptimizer CreateOptimizer(OptimizerType type, double learningRate, double beta1 = 0.9, double beta2 = 0.999)
        {
            switch (type)
            {
                case OptimizerType.SGD:
                    return new SGDOptimizer(learningRate);
                case OptimizerType.Adam:
                    return new AdamOptimizer(learningRate, beta1, beta2);
                default:
                    throw new ArgumentException($"Optimizer type {type} is not recognized.", nameof(type));
            }
        }
    }


    /// <summary>
    /// Implements the Stochastic Gradient Descent (SGD) optimization algorithm.
    /// </summary>
    /// <remarks>The <see cref="SGDOptimizer"/> class provides a simple implementation of the SGD algorithm,
    /// which is commonly used in training machine learning models. It updates model parameters by moving them in the
    /// direction of the negative gradient of the loss function, scaled by a learning rate.</remarks>
    public class SGDOptimizer : IOptimizer
    {
        private double _learningRate;

        public SGDOptimizer(double learningRate)
        {
            _learningRate = learningRate;
        }

        public void InitializeState(int layersCount, List<int> layerSizes)
        {
            // La SGD n'a pas d'état interne (V et S), donc cette méthode peut rester vide.
        }

        public mnMatrix Update(mnMatrix parameter, mnMatrix gradient, int layerIndex, int t, OptimizerParameterType type)
        {
            // Formule SGD: Paramètre = Paramètre - alpha * Gradient
            return parameter.Subtract(gradient.Multiply(_learningRate));
        }
    }


    /// <summary>
    /// Implements the Adam optimization algorithm for training neural networks.
    /// </summary>
    /// <remarks>The Adam optimizer is an adaptive learning rate optimization algorithm designed to handle
    /// sparse gradients on noisy problems. It maintains separate learning rates for each parameter by using estimates
    /// of first and second moments of the gradients. This class provides methods to initialize the optimizer's state
    /// and update parameters during training.</remarks>
    public class AdamOptimizer : IOptimizer
    {
        private readonly double alpha; // taux d'apprentissage
        private readonly double beta1; // taux de décroissance pour la moyenne mobile des gradients
        private readonly double beta2; // taux de décroissance pour la moyenne mobile des carrés des gradients
        private readonly double epsilon = 1e-8; // petit nombre pour éviter la division par zéro

        // Variables d'état pour V (moyenne mobile) et S (variance mobile)
        private readonly List<mnMatrix> V_W, S_W;
        private readonly List<mnMatrix> V_b, S_b;
        private readonly List<mnMatrix> V_gamma, S_gamma;
        private readonly List<mnMatrix> V_beta, S_beta;

        public AdamOptimizer(double learningRate, double beta1 = 0.9, double beta2 = 0.999)
        {
            alpha = learningRate;
            this.beta1 = beta1;
            this.beta2 = beta2;

            // Initialiser les listes
            V_W = new List<mnMatrix>();
            S_W = new List<mnMatrix>();
            V_b = new List<mnMatrix>(); 
            S_b = new List<mnMatrix>();
            V_gamma = new List<mnMatrix>();
            S_gamma = new List<mnMatrix>();
            V_beta = new List<mnMatrix>(); 
            S_beta = new List<mnMatrix>();
        }

        /// <summary>
        /// Initialisation des Matrices (doit être fait une fois) 
        ///</summary>
        public void InitializeState(int layersCount, List<int> dimensions)
        {
            // Initialiser V_W, S_W, etc., avec des matrices de zéros de la taille de W, b, gamma, beta
            for (int l = 0; l < layersCount; l++)
            {
                // Poids (W) : taille [layerSizes[l], layerSizes[l-1]]
                int rowsW = dimensions[l + 1];
                int colsW = dimensions[l];

                V_W.Add(mnMatrix.Build.Dense(rowsW, colsW, 0.0));
                S_W.Add(mnMatrix.Build.Dense(rowsW, colsW, 0.0));

                // Biais (b) : taille [layerSizes[l], 1]. Seulement pour les matrices, on utilise un placeholder [0,0] pour les couches sans biais.
                if (l == layersCount - 1) // Le biais est seulement à la couche de sortie dans notre architecture normalisée
                {
                    V_b.Add(mnMatrix.Build.Dense(rowsW, 1, 0.0));
                    S_b.Add(mnMatrix.Build.Dense(rowsW, 1, 0.0));
                }
                else
                {
                    // Placeholder: Ajout d'une matrice vide pour que les indices correspondent à l'indice de couche
                    V_b.Add(mnMatrix.Build.Dense(0, 0, 0.0));
                    S_b.Add(mnMatrix.Build.Dense(0, 0, 0.0));
                }

                // Gamma et Beta (BN) : taille [layerSizes[l], 1]
                if (l < layersCount - 1)
                {
                    V_gamma.Add(mnMatrix.Build.Dense(rowsW, 1, 0.0));
                    S_gamma.Add(mnMatrix.Build.Dense(rowsW, 1, 0.0));
                    V_beta.Add(mnMatrix.Build.Dense(rowsW, 1, 0.0));
                    S_beta.Add(mnMatrix.Build.Dense(rowsW, 1, 0.0));
                }
                else
                {
                    // Placeholders pour la couche de sortie (pas de BN)
                    V_gamma.Add(mnMatrix.Build.Dense(0, 0, 0.0));
                    S_gamma.Add(mnMatrix.Build.Dense(0, 0, 0.0));
                    V_beta.Add(mnMatrix.Build.Dense(0, 0, 0.0));
                    S_beta.Add(mnMatrix.Build.Dense(0, 0, 0.0));
                }
            }
        }


        /// <summary>
        /// Logique de Mise à Jour Adam
        /// </summary>
        /// <param name="parameter"> </param>
        /// <param name="gradient"></param>
        /// <param name="layerIndex"></param>
        /// <param name="t"></param>
        /// <param name="type"></param>
        /// <returns></returns>
        public mnMatrix Update(mnMatrix parameter, mnMatrix gradient, int layerIndex, int t, OptimizerParameterType type)
        {
            // Ajustement de l'indice de la liste (index de la couche - 1, car les listes d'état commencent à l = 1)
            int listIndex = layerIndex - 1;

            // Sélection des listes V et S
            List<mnMatrix> V, S;
            switch (type)
            {
                case OptimizerParameterType.W: V = V_W; S = S_W; break;
                case OptimizerParameterType.b: V = V_b; S = S_b; break;
                case OptimizerParameterType.Gamma: V = V_gamma; S = S_gamma; break;
                case OptimizerParameterType.Beta: V = V_beta; S = S_beta; break;
                default: throw new ArgumentException("Unknown parameter type.");
            }

            // Mise à jour des moments (V et S)
            // V[l] = _beta1 * V[l] + (1 - _beta1) * gradient
            V[listIndex] = V[listIndex].Multiply(beta1).Add(gradient.Multiply(1.0 - beta1));

            // S[l] = _beta2 * S[l] + (1 - _beta2) * gradient^2
            mnMatrix squaredGradient = gradient.PointwiseMultiply(gradient);
            S[listIndex] = S[listIndex].Multiply(beta2).Add(squaredGradient.Multiply(1.0 - beta2));

            // Correction du biais (Bias Correction)
            double beta1_t = Math.Pow(beta1, t);
            double beta2_t = Math.Pow(beta2, t);

            // V_corr = V[l] / (1 - beta1_t)
            mnMatrix V_corr = V[listIndex].Divide(1.0 - beta1_t);

            // S_corr = S[l] / (1 - beta2_t)
            mnMatrix S_corr = S[listIndex].Divide(1.0 - beta2_t);

            // 3. Mise à jour finale
            // update_term = (V_corr) / (sqrt(S_corr) + epsilon)
            mnMatrix update_term = V_corr.PointwiseDivide(S_corr.Map(s => Math.Sqrt(s) + epsilon));

            // Paramètre = Paramètre - alpha * update_term
            return parameter.Subtract(update_term.Multiply(alpha));
        }
    }
}
