function [theta_t, ObjectiveFunction, numVar, VarMin, VarMax] = ...
    CreateProblem_NoPlot(Function)

switch Function

    case 'Function 2'

        % Drop-Wave Function

        theta_t = [0.11 0.75 2.71 1.48];

        [X1,X2] = meshgrid(-5:0.1:5,-5:0.1:5);

        Y = theta_t(1) - ...
            (1 + theta_t(2).*cos(12.*sqrt(X1.^2+X2.^2))) ./ ...
            (0.5.*(theta_t(3).*X1.^2 + ...
            theta_t(4).*X2.^2) + 2);

        x = [X1(:) X2(:)];

        y = Y(:);


        % Objective Function

        ObjectiveFunction = @(theta) ...
            Drop_Wave_Function(x,y,theta);


        % Number of Variables

        numVar = 4;


        % Variable Bounds

        VarMin = -2;

        VarMax = 5;


    otherwise

        error('Only Function 2 is implemented.');

end

end


%% Drop-Wave Function

function MSE = Drop_Wave_Function(x,y,theta)

y_hat = theta(1) - ...
    (1 + theta(2).*cos(12.*sqrt(...
    x(:,1).^2 + x(:,2).^2))) ./ ...
    (0.5.*(theta(3).*x(:,1).^2 + ...
    theta(4).*x(:,2).^2) + 2);


% Mean Squared Error

MSE = immse(y,y_hat);

end