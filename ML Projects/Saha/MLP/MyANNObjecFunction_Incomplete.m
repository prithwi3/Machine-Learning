function [J, GradJ] = MyANNObjecFunction_Incomplete(ANN_Weights, ...
    NumFeatures, ...
    hiddenLayerSize, ...
    NumClasses, ...
    x, t, lambda)

% This function implements the "multi-layer perceptron" objective function
% and gradient for a two layer MLP.

%%% PHASE 0:
% Reshape ANN_Weights back into the weight matrices theta1 and theta2.

theta1 = reshape(ANN_Weights(1:hiddenLayerSize * (NumFeatures + 1)), ...
    hiddenLayerSize, (NumFeatures + 1));

theta2 = reshape(ANN_Weights((1 + (hiddenLayerSize * (NumFeatures + 1))):end), ...
    NumClasses, (hiddenLayerSize + 1));

% Number of Training Observations
M = size(x, 2);

% Initialize objective value and gradients
J = 0;
Grad_theta1 = zeros(size(theta1));
Grad_theta2 = zeros(size(theta2));

% ********************* Write Your Code Here *********************
%%%% See the MLP Lecture Notes for Back-Propagation Algorithm

%%% PHASE 1: Forward Propagation

% Calculate Output of First Layer
% Add a bias unit to the input data
a1 = [ones(1, M); x];

% Calculate weighted inputs to hidden layer
z2 = theta1 * a1;

% Apply activation function to hidden layer
a2 = sigmf(z2, [1 1]);

% Calculate Output of Second Layer
% Add a bias unit to hidden layer outputs
a2_aug = [ones(1, M); a2];

% Calculate weighted inputs to output layer
z3 = theta2 * a2_aug;

% Apply activation function to output layer
a3 = sigmf(z3, [1 1]);

% Assign a3 as the output of the network
f = a3;

% Calculate Logistic Regression Objective Value
% Clip predictions slightly to avoid log(0)
f_safe = min(max(f, eps), 1 - eps);

J = 0;

for i = 1:M
    J = J + sum(t(:,i) .* log(f_safe(:,i)) + ...
        (1 - t(:,i)) .* log(1 - f_safe(:,i)));
end

J = -1/M * J;

% Add Regularization Term to Objective Function
J = J + (lambda/(2*M)) * ...
    (sum(sum(theta1(:,2:end).^2)) + ...
     sum(sum(theta2(:,2:end).^2)));

%%% PHASE 2: Back Propagation

% Initialize accumulated gradients
Delta1 = zeros(size(theta1));
Delta2 = zeros(size(theta2));

for i = 1:M

    % Perform Forward Propagation to calculate layer outputs

    % Input layer output (including bias)
    a1 = [1; x(:,i)];

    % Output of hidden layer
    z2 = theta1 * a1;
    a2 = sigmf(z2, [1 1]);

    % Add bias to hidden layer output
    a2_aug = [1; a2];

    % Calculate output of output layer
    z3 = theta2 * a2_aug;
    a3 = sigmf(z3, [1 1]);

    % Calculate error in output layer
    delta3 = a3 - t(:,i);

    % Calculate error in hidden layer
    delta2 = (theta2(:,2:end)' * delta3) .* ...
        a2 .* (1 - a2);

    % Update gradients
    Delta1 = Delta1 + delta2 * a1';
    Delta2 = Delta2 + delta3 * a2_aug';

end

% Normalize Gradients by Number of Observations
Grad_theta1 = 1/M * Delta1;
Grad_theta2 = 1/M * Delta2;

% Add Regularization to Gradients
Grad_theta1(:,2:end) = Grad_theta1(:,2:end) + ...
    (lambda/M) * theta1(:,2:end);

Grad_theta2(:,2:end) = Grad_theta2(:,2:end) + ...
    (lambda/M) * theta2(:,2:end);

% *****************************************************************

% Unroll gradients
GradJ = [Grad_theta1(:); Grad_theta2(:)];

end