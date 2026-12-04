
function [Initial_theta] = RandomInitialWeights_Incomplete(In, Out)

% This function generates random initial weights for an MLP layer
% with "In" incoming connections and "Out" outgoing connections.

% Initial weight matrix
Initial_theta = zeros(Out, 1 + In);

% ********************* Write Your Code Here *********************

% Random weight range
Range = 0.1; % Don't Change This Line

% Generate random weights between -Range and +Range
Initial_theta = rand(Out, In + 1) * (2 * Range) - Range;

% *****************************************************************

end
