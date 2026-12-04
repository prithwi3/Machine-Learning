
%% Reference
% Part of this code was adopted from:
% https://www.mathworks.com/matlabcentral/fileexchange/69378-kernel-principal-component-analysis-kpca
%
% This code was modified for MECE 788: Applied Computational Intelligence
% for Engineering, University of Alberta, Winter 2021.

function [MappedData] = KernelPCA_Incomplete(Input, Kernel, d)
% This function performs Kernel PCA on input data.
% Input: M-by-p matrix (M = number of observations, p = number of features)
% Kernel: Structure containing "Type" and "Parameter"
% d: Number of mapped features

% Compute the Kernel Matrix
K = ComputeKernelMatrix(Input, Kernel);

% Center Kernel Matrix
OneMatrix = ones(size(K)) ./ size(K,1);
K_center = K - OneMatrix*K - K*OneMatrix ...
    + OneMatrix*K*OneMatrix;

% Perform Eigenvalue Decomposition
[EigVec, EigVal] = eigs(K_center/size(K_center,1), ...
    size(K_center,1));
lambda = diag(EigVal);

% Sort Eigenvectors using Eigenvalues
[~, index] = sort(lambda, 'descend');
EigVec = EigVec(:, index);

% Calculate the Mapped Data
MappedData = EigVec(:,1:d)' * K_center;

end


function [K] = ComputeKernelMatrix(X, Kernel)
% Calculates the kernel matrix for input data X.
% X: M-by-p matrix
% Kernel.Type: Kernel name
% Kernel.Parameter: Parameter for the selected kernel

% Squared Euclidean distances between observations
XX = X * X';
sx = sum(X.^2, 2);
D2 = max(sx + sx' - 2*XX, 0);
D = sqrt(D2);

switch Kernel.Type

    case 'Linear'
        K = (X*X').^Kernel.Parameter;

    case 'Polynomial'
        % Polynomial kernel
        K = (1 + XX).^Kernel.Parameter;

    case 'Gaussian'
        % Existing Gaussian implementation
        sx = sum(X.^2, 2);
        sy = sum(X.^2, 2);
        xy = 2*(X*X');
        K = exp(((xy-sx)-sy')./Kernel.Parameter^2);

    case 'HypTan'
        % Hyperbolic tangent kernel
        K = tanh(Kernel.Parameter * XX);

    case 'Laplacian'
        % Laplacian kernel
        K = exp(-D ./ Kernel.Parameter);

    case 'RationalQuadratic'
        % Rational quadratic kernel
        K = 1 - D2 ./ (D2 + Kernel.Parameter);

    case 'MultiQuadric'
        % Multiquadric kernel
        K = sqrt(D2 + Kernel.Parameter);

    case 'Power'
        % Power kernel
        K = -(D .^ Kernel.Parameter);

    case 'Log'
        % Log kernel
        K = -log(D .^ Kernel.Parameter + 1);

    otherwise
        error('Unknown kernel type: %s', Kernel.Type);

end

end