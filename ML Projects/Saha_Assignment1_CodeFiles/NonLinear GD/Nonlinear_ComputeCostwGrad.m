function [J, gradJ] = Nonlinear_ComputeCostwGrad(x, y, theta)
%  J = Linear_ComputeCost(x, y, theta) computes the
% (1) objective function using theta as the parameter and
% (2) value of gradient uinsg theta and x


% Initialize some useful values
M = length(y); % number of observations

% You need to return the following variables correctly
J = 0;
gradJ = zeros(length(theta),1);

% ************ Add You Code Here ***********
% Instructions:
% (1) Calculate the objective function for the given x, y, and theta
% (2) Calculate the gradient value for the given x, y, and theta

 % J = ...;
 % Model prediction
 h = theta(1) ...
     + theta(2) .* x(:,2) .* sin(4 .* x(:,2)) ...
     + theta(3) .* x(:,3) .* sin(2 .* x(:,3));

 % Objective function
 e = h - y;

 J = (1/(2*M)) * sum(e.^2);

 if nargout > 1 % gradient required

     % Gradient with respect to theta_0
     gradJ(1) = (1/M) * sum(e);

     % Gradient with respect to theta_1
     gradJ(2) = (1/M) * sum( ...
         e .* x(:,2) .* sin(4 .* x(:,2)));

     % Gradient with respect to theta_2
     gradJ(3) = (1/M) * sum( ...
         e .* x(:,3) .* sin(2 .* x(:,3)));

end


% ******************************************

end