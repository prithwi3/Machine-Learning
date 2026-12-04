function [K] = KernelFunction_Incomplete(Kernel)
% =========================================================
% KERNEL FUNCTION
%
% Kernel.Type:
%   'Linear'
%   'Gaussian'
%   'Logistic'
%   'HypTan'
%
% Kernel.Parameter:
%   Linear   -> beta
%   Gaussian -> sigma
%   Logistic -> beta
%   HypTan   -> [beta0 beta1]
%
% Formulas follow MEC E 694 Week 7 lecture notes.
% =========================================================

switch Kernel.Type

    case 'Linear'

        beta = Kernel.Parameter;

        K = @(xi,xj) ...
            (1 + xi' * xj)^beta;


    case 'Gaussian'

        % K(xi,xj) =
        % exp(-(1/(2*sigma^2))*||xi-xj||^2)

        sigma = Kernel.Parameter;

        K = @(xi,xj) ...
            exp( ...
            -(1/(2*sigma^2)) * ...
            sum((xi-xj).^2));


    case 'Logistic'

        % K(xi,xj) =
        % 1/(1+exp(-beta*||xi-xj||^2))

        beta = Kernel.Parameter;

        K = @(xi,xj) ...
            1 ./ ...
            (1 + exp( ...
            -beta * sum((xi-xj).^2)));


    case 'HypTan'

        % K(xi,xj) =
        % tanh(beta0 + beta1*xi'*xj)

        if numel(Kernel.Parameter) ~= 2
            error(['For HypTan, Kernel.Parameter must be ', ...
                '[beta0 beta1].']);
        end

        beta0 = Kernel.Parameter(1);
        beta1 = Kernel.Parameter(2);

        K = @(xi,xj) ...
            tanh(beta0 + beta1*(xi' * xj));


    otherwise

        error('Unknown kernel type: %s',Kernel.Type);

end

end