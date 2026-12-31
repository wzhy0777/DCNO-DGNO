function [I]=int_kernel_ele(x,y1,y2,f1,f2,a)
% 
% compute I = int_y1^y2 K(x-y) f(y) dy , f(y) is linear interpolation over [y1,y2]
% 
%  Kernel K(x) = 1/sqrt(x^2+a^2);
% 
k = (f2-f1)/(y2-y1); 

y1t = y1-x; y2t = y2-x;  y2s= max(abs(y1t),abs(y2t)); y1s = min(abs(y1t),abs(y2t));

% I1  = int_y1^y2 K(x-y) dy 
if(y1t*y2t >0 )

	I1 =log(y2s+sqrt(y2s^2+a^2))-log(y1s + sqrt(y1s^2+a^2));

elseif(y1t*y2t <0)

	I1 = log( y1s + sqrt(y1s.^2+a^2) ) + log(y2s + sqrt(y2s^2+a^2)) - 2*log(a);

else

	I1 = log(y2s + sqrt(y2s^2+a^2) ) -log(a);

end

I2 = sqrt(y2t.^2+a^2)-sqrt(y1t^2+a^2); %I2 = int_y1^y2 K(x-y) (y-x) dy

I = k*I2 + (k*(x-y1)+f1)*I1;

end
