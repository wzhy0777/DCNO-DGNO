function [I]=int_exp_ele(x,y1,y2,f1,f2,xs,ws)
%
% compute I = int_y1^y2 K_{ES}(x-y) f(y) dy , f(y) is linear interpolation over [y1,y2]
% 
%  K_{ES}(x) = sum ws(j) exp(-xs(j) |x|)
%
k = (f2-f1)/(y2-y1); 

y1t = y1-x; y2t = y2-x;  
ymin = min(abs(y1t),abs(y2t)); 
ymax = max(abs(y1t),abs(y2t)); 
if( abs(y1t) > abs(y2t) ) 
	sgn = sign(y1t);
else
	sgn = sign(y2t);
end;

i1 = find(abs(xs)<1e-4); 
% I1  = int_y1^y2 K_{ES}(x-y) dy 
a = ymin; b = ymax;
if(y1t*y2t >0 )

	t = 1./xs.*( exp(-xs*ymin)-exp(-xs*ymax) ) ;
	t(i1) = (b-a)+(a^2-b^2)*.5*xs(i1) + (b^3-a^3)/6.0*xs(i1).^2 ;
	t(i1) = t(i1)+ (a^4-b^4)/24.0*xs(i1).^3+ (b^5-a^5)/120.0*xs(i1).^4;

	I1 = sum( ws.t );

elseif(y1t*y2t <0)

	t = 1./xs.*( 2-exp(-xs*ymin)-exp(-xs*ymax) )  ;
	t(i1) = (a+b)-(a^2+b^2)*.50*xs(i1)+ (a^3+b^3)/6.0*xs(i1).^2;
	t(i1) = t(i1)-(a^4+b^4)/24.0*xs(i1).^3 + (a^5+b^5)/120.0*xs(i1).^4;
	I1 = sum( ws.*t);

else
	t =1./xs.*( 1.0-exp(-xs*ymax) ) ;
	t(i1) = b - b^2/2.*xs(i1) + b^3*xs(i1).^2/6.0-b^4*xs(i1).^3/24.0;
	t(i1) = t(i1) + b^5*xs(i1).^4/120.0;
	I1 = sum( ws.*t);

end


t = 1./xs.^2.*( exp(-xs*ymin).*(1+ymin*xs)-exp(-xs*ymax).*(1+ymax*xs) ) ;
t(i1) = 0.5*(b^2-a^2) + (b^3-a^3)/3.0*xs(i1) + (b^4-a^4)/8.0*xs(i1).^2;
t(i1) = t(i1) + (b^5-a^5)/30.0*xs(i1).^3 + (b^6-a^6)/144.0*xs(i1).^4;

I2 = sgn*sum( ws.*t);

%I2 = 0.0;


I = k*I2 + (k*(x-y1)+f1)*I1;

end
