-- Incremental migration: add dbo.patentes exact-match whitelist table

USE [trucktime];
GO

IF OBJECT_ID(N'dbo.patentes', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.patentes (
        patente VARCHAR(7) NOT NULL PRIMARY KEY
    );
END;
GO
