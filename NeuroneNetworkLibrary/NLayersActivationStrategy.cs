using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNetworkLibrary
{
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = Matrix<double>;
    using mnVector = Vector<double>;

    // Enumération des choix
    public enum ActivationType
    {
        Sigmoid,
        ReLU,
        //Tanh // Optionnelle, mais souvent utilisée
    }

    // Interface de la Stratégie d'Activation
    public interface IActivationFunction
    {
        // Applique la fonction (e.g., Sigmoid, ReLU)
        mnMatrix Activate(mnMatrix Z);

        // Applique la dérivée (e.g., SigmoidPrime, ReLUPrime)
        mnMatrix Derivative(mnMatrix Z);
    }

    // Stratégie pour ReLU
    public class ReLUActivation : IActivationFunction
    {
        public mnMatrix Activate(mnMatrix Z)
        {
            return Z.Map(z => Math.Max(0.0, z));
        }

        public mnMatrix Derivative(mnMatrix Z)
        {
            return Z.Map(z => z > 0.0 ? 1.0 : 0.0);
        }
    }

    // Stratégie pour Sigmoïde
    public class SigmoidActivation : IActivationFunction
    {
        // Limite MaxExpValue ~709.78 pour éviter Math.Exp(x) > Double.MaxValue
        private const double MaxExpValue = 700.0;

        /// <summary>
        /// fonction d'activation sigmoïde
        /// </summary>
        /// <param name="Z"> matrice Z</param>
        /// <returns></returns>
        public mnMatrix Activate(mnMatrix Z)
        {
            // A = 1.0 / (1.0 + Math.Exp(-Z))

            // Z.Map applique la fonction sur chaque élément z de la matrice Z
            var sigmoid_resultat = Z.Map(z =>
            {
                // Tronque z pour éviter le dépassement arithmétique dans l'exponentielle
                double clippedZ = Math.Max(Math.Min(z, MaxExpValue), -MaxExpValue);

                // Retourne la Sigmoïde stabilisée
                return 1.0 / (1.0 + Math.Exp(-clippedZ));
            });

 
            return sigmoid_resultat;
        }


        /// <summary>
        /// Dérivée de la Sigmoïde par rapport à Z: sigma'(Z) = sigma(Z) * (1 - sigma(Z)).
        /// Nécessite la fonction Sigmoid(Z).
        /// </summary>
        public mnMatrix Derivative(mnMatrix Z)
        {
            mnMatrix A = Activate(Z); //Sigmoid(Z);
            return A.PointwiseMultiply(A.Map(a => 1.0 - a));
        }
    }

    public static class ActivationFactory
    {
        public static IActivationFunction Create(ActivationType type)
        {
            return type switch
            {
                ActivationType.ReLU => new ReLUActivation(),
                ActivationType.Sigmoid => new SigmoidActivation(),
                // Ajoutez d'autres types ici
                _ => new SigmoidActivation(), // Fallback standard
            };
        }
    }
}
