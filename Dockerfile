FROM python:3.13.18-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY infergrid/ infergrid/
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["python", "-m", "infergrid"]
CMD ["serve", "--bind", "0.0.0.0"]
