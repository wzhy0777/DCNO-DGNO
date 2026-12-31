function  y= fun6(a0,x0)
if( real(a0)<0 ) 
	disp('error in negative exponent')
end
if(abs(a0) >1e-3)

 y = ( exp(-a0*(1.0-x0))-(1.0+a0)*exp(-a0*x0)+2.0*a0*(1.0-x0) )/a0^2;

else
	y = 0.5 +1.0/6.0*( -1 + 3*x0-6*x0^2+2*x0^3)*a0 + 1.0/24.0*(1-4*x0+6*x0^2)*a0^2;
	y = y + 1/120.0*( -1 + 5*x0 -10*x0^2+10*x0^3 -10*x0^4 + 2*x0^5)*a0^3;
	y = y + 1/720.0*(1-6*x0+15*x0^2-20*x0^3 +15*x0^4)*a0^4;



end
end


